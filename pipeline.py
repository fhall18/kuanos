import argparse
import asyncio
import logging
from src.fetch_weather import fetch_weather_forecast
from src.fetch_usgs import fetch_usgs_latest
from src.etl import transform, load_to_parquet, load_usgs_to_parquet
from src.inference import run_inference
from src.forecast_usgs import run_usgs_forecast
from src.status import run as run_beach_status

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)

# ── Config — swap these for your location ────────────────────────────────────
LATITUDE  = 44.4759   # Burlington, VT
LONGITUDE = -73.2121
# ─────────────────────────────────────────────────────────────────────────────

def _str_to_bool(value: str) -> bool:
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")


def main(write: bool = True):
    log.info(f"Pipeline start | write_data={write}")
    if not write:
        log.info("Test run: nothing will be written to data/")

    # Extract weather forecast
    raw = fetch_weather_forecast(LATITUDE, LONGITUDE)
    log.info(f"Fetched {len(raw)} forecast rows")

    # Extract latest USGS readings. A USGS outage should not stop the weather pipeline.
    latest_usgs = None
    try:
        latest_usgs = fetch_usgs_latest()
        for r in latest_usgs.itertuples():
            log.info(f"USGS {r.column}: {r.value} at {r.datetime_local} ({r.age_hours}h old)")
        if write:
            load_usgs_to_parquet(latest_usgs)
    except Exception as e:
        log.error(f"USGS fetch failed: {e}")

    # Transform
    log.info("Starting data transformation")
    transformed = transform(raw)

    # Load
    if write:
        total_rows = load_to_parquet(transformed)
        log.info(f"Parquet file now has {total_rows} total rows")

    # Inference
    results = run_inference(transformed, write=write)
    log.info(f"Inference results: {results}")

    # USGS forecast. It combines weather_history with `raw`, so it still sees
    # the new forecast when load_to_parquet was skipped.
    if latest_usgs is not None and not latest_usgs.empty:
        try:
            n = run_usgs_forecast(raw, latest_usgs, write=write)
            log.info(f"USGS forecast rows: {n}")
        except Exception as e:
            log.error(f"USGS forecast failed: {e}")

    # Beach status
    log.info("Scraping beach statuses")
    try:
        beach_status = run_beach_status(write=write)
        if beach_status is not None:
            log.info(f"Last updated: {beach_status['updated_at'].max()}")
        else:
            log.warning("No beach status available")
    except Exception as e:
        log.error(f"Beach scrape failed: {e}")

    log.info("Pipeline complete")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the daily HAB forecast pipeline.")
    parser.add_argument(
        "--write-data", type=_str_to_bool, default=True, metavar="true|false",
        help="save fetched data, features and predictions to data/ (default: true). "
             "Pass false to test a run without changing any files.",
    )
    args = parser.parse_args()
    main(write=args.write_data)