# A forecasting service for predicting hazardous algal blooms (HABs) for Burlington, VT Lake Champlain 

### Some useful links:
* [Burlington beach closures](https://www.burlingtonvt.gov/1219/Beach-Closure-Tracker)
* [Some useful data stories](https://storymaps.arcgis.com/collections/0cc5a840e6904201825284a058844c1b?item=9)
* [Click to download history of beach closures, 2016-Last year](https://www.burlingtonvt.gov/documentcenter/view/9736)
* [BTVstat page with other helpful data](https://www.burlingtonvt.gov/Search?searchPhrase=beach%20closures&pageNumber=1&perPage=10&departmentId=-1)
* [Vermont water quality data](https://dec.vermont.gov/watershed/lakes-ponds/monitor/lake-champlain-long-term-monitoring-project)

# How the pipeline runs

> python pipeline.py --write-data false

A GitHub Actions job runs `pipeline.py` once a day. Each step pulls or computes data and appends it to a Parquet file in `data/`. The job then commits `data/` back to the repo.

```
 GitHub Actions (.github/workflows/daily_pipeline.yml)
 daily at 08:18 UTC, or on manual dispatch
                       │
                       ▼
               python pipeline.py
                       │
         ┌─────────────┴────────────┐
         ▼                          ▼
┌──────────────────┐       ┌──────────────────┐
│ fetch_weather.py │       │ fetch_usgs.py    │
│ 7-day hourly     │       │ latest river and │
│ forecast         │       │ lake readings    │
└────────┬─────────┘       └────────┬─────────┘
         ▼                          ▼
┌──────────────────┐       ┌──────────────────┐
│ etl.py           │       │ etl.py           │
│ transform +      │       │ load_usgs_to_    │
│ load_to_parquet  │       │ parquet          │
└────────┬─────────┘       └────────┬─────────┘
         │                          │
         ├──────────────┐           │
         ▼              ▼           ▼
┌──────────────────┐  ┌──────────────────────┐
│ inference.py     │  │ forecast_usgs.py     │
│ HAB risk score   │  │ river and lake       │
│ per hour         │  │ forecast, by day     │
└────────┬─────────┘  └──────────┬───────────┘
         └───────────┬───────────┘
                     ▼
            ┌──────────────────┐
            │ status.py        │
            │ beach closures   │
            └────────┬─────────┘
                     ▼
        Actions commits data/ to the repo
```

Each step records problems instead of stopping the run, so an outage at USGS or the city GIS server does not block the weather and HAB results. Problems that count: the weather fetch returns no rows, a USGS gauge returns nothing or has not reported for 24 hours, HAB inference produces no predictions, the USGS forecast errors, or the beach scrape falls back to cached data. The job commits whatever data was produced, then fails if anything was recorded. GitHub emails the failed run to the person who last edited the workflow's schedule, and the run page lists the problems.

## What each file in `src/` does

| File | Role | Reads | Writes |
|---|---|---|---|
| `fetch_weather.py` | Pulls a 7-day hourly forecast for Burlington from the Open-Meteo API: temperature, humidity, rain, wind, cloud cover, solar radiation and UV. Also provides `_make_session()`, a `requests` session that retries on timeouts and 5xx errors, which the USGS fetcher reuses. | Open-Meteo API | nothing (returns a DataFrame) |
| `fetch_usgs.py` | Pulls readings from the USGS Water Data API for two gauges: Winooski River discharge, and Lake Champlain water temperature and elevation. `fetch_usgs_latest()` gets the newest 15-minute reading for the daily run. `fetch_usgs_daily()` gets daily means back to 2016 for training. `discover_time_series()` lists what a gauge records, for when a sensor goes quiet. Set `USGS_API_KEY` to raise the rate limit. | USGS Water Data API | nothing (returns a DataFrame) |
| `etl.py` | `transform()` adds the model features to the forecast: 24h and 72h rolling temperature, rain and wind, prior-day averages, month and day of year. It uses the last 4 days of `weather_history.parquet` so the rolling windows have data. `load_to_parquet()` appends the raw forecast to history and keeps every pull, so you can compare forecasts made on different days for the same hour. `load_usgs_to_parquet()` appends new USGS readings and skips repeats. | `weather_history.parquet`, `usgs_history.parquet` | `weather_history.parquet`, `usgs_history.parquet` |
| `inference.py` | Loads the LightGBM HAB model from `model/gbm_regression_model.txt` and scores every future hour of the transformed forecast. The score is rounded and clipped to 0 to 1. If no model file exists it logs a message and skips. | `model/gbm_regression_model.txt`, `model/config_regression.json` | `predictions.parquet` |
| `forecast_usgs.py` | Forecasts Winooski discharge, lake temperature and lake elevation for each day of the weather forecast, up to 8 days past the latest reading. One LightGBM model per target predicts the change from the latest reading, using daily weather, recent rain and temperature, and day of year. Run `python -m src.forecast_usgs train` to fetch USGS history and train the models. Until then the pipeline skips this step. | `weather_history.parquet`, `model/usgs_*_model.txt`, `model/config_usgs.json` | `usgs_forecast.parquet` |
| `status.py` | Reads the current status of each Burlington beach (open, alert, closed for cyanobacteria) from the city's ArcGIS endpoint. If the request fails it returns the last saved status. Can also run on its own: `python -m src.status`. | City of Burlington ArcGIS | `beach_status.parquet` |
| `train.py` | Placeholder. It only has imports so far. The code that trained the HAB models in `model/` is not in this repo yet. | | |

## Local setup

The repo uses [uv](https://docs.astral.sh/uv/), [Task](https://taskfile.dev/) and Python 3.11 (pinned in `.python-version`).

```
task install                                   # rebuilds .venv with the pipeline and dev packages
uv run python pipeline.py --write-data false   # test run; writes nothing to data/
```

`requirements.txt` is what GitHub Actions installs. Keep it in step with the main `dependencies` in `pyproject.toml`.

# Harmful Algal Blooms (HABs)

## What Is a Harmful Algal Bloom?

Algal blooms are a natural phenomenon that occur when populations of algae rapidly increase in water bodies like oceans, bays, and freshwater systems. They become *harmful* when they involve toxin-producing species or grow dense enough to cause environmental damage. Not all blooms are toxic — some are just a nuisance — but the ones that are can be seriously dangerous to humans, pets, livestock, fish, and wildlife.

---

## Cyanobacteria and Blue-Green Algae — What's the Difference?

They're the same thing, just with different names. Cyanobacteria (also known as blue-green algae) are a type of photosynthetic bacteria that, like algae, derive their energy from photosynthesis. They're not technically algae at all — they're bacteria — but they behave so similarly that the name stuck. They often (but not always) discolor water bright green or blue-green and form a surface scum.

---

## Do All HABs Produce the Same Toxins?

No — it depends on the organism and the environment. There are two main categories:

### Freshwater HABs (Cyanobacteria)
Dominated by cyanobacteria, these blooms produce **cyanotoxins** such as microcystin, cylindrospermopsin, and anatoxins, which cause a range of health effects from minor to life-threatening. The most common in the US are **microcystins** — liver toxins that can cause gastrointestinal illness in humans and mortality in pets, livestock, and wildlife.

### Marine (Saltwater) HABs (Red Tides)
Mostly caused by dinoflagellates and diatoms. Red tides are caused by the dinoflagellate *Karenia brevis*, which produces **brevetoxin** — a toxin that affects the central nervous system of fish and marine wildlife. Other common marine toxins include saxitoxin, domoic acid, ciguatoxins, and okadaic acid. Some of these cause shellfish poisoning syndromes (neurotoxic, amnesic, diarrhetic) in humans who eat contaminated seafood.

> **Notable example:** In 2018 in Florida, cyanobacterial-laden freshwater from Lake Okeechobee was released down the Caloosahatchee River at the same time that red tide was gathering along the coast — potentially exposing residents to a mixture of both microcystin (liver toxin) and brevetoxin (neurotoxin) simultaneously.

---

## What Causes HABs?

The main drivers are warm water, lots of sunlight, and nutrient pollution — particularly nitrogen and phosphorus. Primary sources include:

- Agricultural runoff
- Municipal wastewater discharge
- Heavy rainfall and storm events (which stir up nutrient-rich sediment)
- Climate change (warming water temperatures)

---

## Are HABs Getting Worse Due to Climate Change?

Yes. Toxic cyanobacteria thrive at warmer temperatures, with growth accelerating at water temperatures above 25°C. As surface waters warm, the water column increasingly stratifies, which further favors cyanobacterial dominance. For example, warming temperatures in Lake Erie have contributed to large HABs that now last into the early winter months, and in recent years such blooms have been found more often and in more places across the United States.

Rising CO₂ levels, sea-level rise, and drought-driven salinity increases are all compounding the problem.

---

## Key Facts

- HABs cost the US an estimated **$82 million per year** in impacts to fishing and tourism industries.
- Some species release neurotoxins that become **airborne**, causing direct respiratory impacts on nearby humans and animals — even people on the beach who never touch the water.
- Under federal law, **NOAA** is primarily responsible for marine and Great Lakes HABs, while the **EPA** handles freshwater HABs.
- Visually, blue-green algae blooms are often described as looking like **pea soup or spilled green paint**, while red tides have a **rusty red** appearance.

---

## Summary

HABs are a broad umbrella term. Cyanobacteria/blue-green algae are the main freshwater culprit, while dinoflagellates drive most marine blooms. Different organisms produce very different toxins with very different health effects. Climate change is making all of it worse.
