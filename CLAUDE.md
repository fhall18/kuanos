# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A daily pipeline that forecasts harmful algal bloom (HAB) risk for Burlington, VT beaches on Lake Champlain. `pipeline.py` is the only entry point. GitHub Actions runs it once a day and commits the updated `data/` back to `main`. README.md has a flow diagram and a per-file table for `src/`.

## Commands

```
task install                                   # rebuild .venv (uv, Python 3.11, main + dev deps)
task run -- --write-data false                 # test run: every step runs, nothing written to data/
task run                                       # real run: appends to data/*.parquet
uv run python -m src.forecast_usgs train       # train USGS forecast models (add --refresh to re-download history)
uv run python -m src.status                    # beach scrape on its own
```

`task run` loads `.env` (skipped if absent); plain `uv run python pipeline.py` does not. There is no test suite and no linter. Check changes with `python3 -m py_compile` and a `--write-data false` run.

Dependencies live in two places on purpose: `pyproject.toml` (local, via uv) and `requirements.txt` (what CI installs with pip). Keep `requirements.txt` equal to the main `[project] dependencies`; the `dev` group is local only.

Always run from the repo root. Every path in `src/` is relative (`Path("data/...")`, `Path("model/...")`), so running from elsewhere reads empty history and writes files in the wrong place.

## Architecture

**Data in git.** `data/*.parquet` are the database. The Actions bot commits to `main` after every run, so local `main` is always behind and a feature branch must not touch `data/`, or it will conflict. `weather_history.parquet` keeps every pull of every hour (dedup key includes `fetched_at`); consumers that want one row per hour sort by `fetched_at` and take the newest.

**Failure semantics and alerting.** `main()` collects problems in a list instead of stopping: empty weather, missing or stale (>24 h) USGS series, zero HAB predictions, a USGS forecast error, or a beach scrape that fell back to cache (`status.run()` returns `(df, error)`). An uncaught exception is appended as "Pipeline crashed". `report()` writes them as `::error` annotations and to `$GITHUB_STEP_SUMMARY`, then the script exits 1. The workflow runs the pipeline with `continue-on-error`, commits `data/`, and only then fails the run, so data is never lost and GitHub's failed-run email is the alert. A new step that can fail should append to `problems`, not raise.

**`--write-data false` threads a `write` flag** into `run_inference`, `run_usgs_forecast` and `status.run`, which print instead of saving. `load_to_parquet` and `load_usgs_to_parquet` have no flag; `pipeline.py` skips them. A new step that writes must honour the flag.

**Timezones are the main trap.**
- Open-Meteo (`timezone=auto`) returns local wall-clock time at one fixed offset per pull, stored in `utc_offset_seconds`. `datetime` in `weather_history.parquet` is tz-naive local time. `etl._to_local()` is the one correct conversion; the old code localized these as UTC and was 5 hours off.
- USGS `datetime` is tz-naive UTC with a separate tz-aware `datetime_local`.
- `forecast_usgs.daily_weather()` expects local wall time; the training archive `data/btv_weather_data_2016_2025.parquet` has it under `time`.

**Two model families, two feature pipelines.**
- HAB: `etl.transform()` must produce every column in `model/config_regression.json["features"]`; `inference.py` skips the run if any are missing. The code that trained this model is not in the repo (`src/train.py` is only imports), so changing a feature definition changes model input silently.
- USGS: `forecast_usgs.py` owns training and inference for three LightGBM models (discharge in log1p space). Each predicts the change from the latest observed reading ("anchor") over a 1–8 day horizon. Models train on observed weather and run on forecast weather. The artifacts it writes to `model/` and `data/usgs_daily_history.parquet` must be committed or CI never runs the forecast step.

**Beach status TLS.** Since 2026-11-03 `maps.burlingtonvt.gov` serves its certificate without the SSL2BUY intermediate. `status.py` appends `certs/ssl2buy-emea-dv.crt` to certifi's bundle in a per-run `mkstemp` file. Do not switch to `verify=False`. The city's certificate expires 2027-05-19; if the scrape breaks again, check the chain with `openssl s_client -showcerts` first.

**Secrets.** `USGS_API_KEY` is optional and only raises the rate limit. Locally it comes from `.env` through Task; in CI from the `USGS_API_KEY` repository secret, which is empty if unset. Copy `.env.example` to `.env`; never commit `.env`.
