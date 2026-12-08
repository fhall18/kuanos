import argparse
import logging
import os
import sys

import pandas as pd

from src.fetch_weather import fetch_weather_forecast
from src.fetch_usgs import SERIES, fetch_usgs_latest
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
USGS_STALE_HOURS = 24  # a gauge that has not reported for this long counts as no data
# ─────────────────────────────────────────────────────────────────────────────


def _str_to_bool(value: str) -> bool:
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")


def main(write: bool = True, problems: list[str] | None = None) -> list[str]:
    """
    Run every step, saving what each one produces, and collect what went wrong
    in `problems` instead of stopping at the first failure. The caller fails
    the run if the list is not empty, which is what triggers alerting.
    """
    if problems is None:
        problems = []
    log.info(f"Pipeline start | write_data={write}")
    if not write:
        log.info("Test run: nothing will be written to data/")

    # Weather forecast. Nothing downstream works without it, so stop here if it is empty.
    raw = fetch_weather_forecast(LATITUDE, LONGITUDE)
    log.info(f"Fetched {len(raw)} forecast rows")
    if raw.empty:
        problems.append("Weather fetch returned no rows")
        return problems

    # Latest USGS readings. A USGS outage is reported but does not stop the weather pipeline.
    latest_usgs = None
    try:
        latest_usgs = fetch_usgs_latest()
        for r in latest_usgs.itertuples():
            log.info(f"USGS {r.column}: {r.value} at {r.datetime_local} ({r.age_hours}h old)")
        got = set(latest_usgs["column"]) if not latest_usgs.empty else set()
        missing = [col for _, col, _ in SERIES if col not in got]
        if missing:
            problems.append(f"USGS returned no data for: {', '.join(missing)}")
        if not latest_usgs.empty:
            for r in latest_usgs[latest_usgs["age_hours"] > USGS_STALE_HOURS].itertuples():
                problems.append(f"USGS {r.column} has not reported for {r.age_hours:.0f} hours")
        if write:
            load_usgs_to_parquet(latest_usgs)
    except Exception as e:
        problems.append(f"USGS fetch failed: {type(e).__name__}: {e}")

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
    if results == 0:
        problems.append("HAB inference produced no predictions (missing model or features; see log)")

    # USGS forecast. It combines weather_history with `raw`, so it still sees
    # the new forecast when load_to_parquet was skipped.
    if latest_usgs is not None and not latest_usgs.empty:
        try:
            n = run_usgs_forecast(raw, latest_usgs, write=write)
            log.info(f"USGS forecast rows: {n}")
        except Exception as e:
            problems.append(f"USGS forecast failed: {type(e).__name__}: {e}")

    # Beach status. status.run() falls back to cached data on failure and
    # returns the reason, so the run can still finish and then report it.
    log.info("Scraping beach statuses")
    try:
        beach_status, beach_error = run_beach_status(write=write)
    except Exception as e:
        beach_status, beach_error = None, f"{type(e).__name__}: {e}"
    if beach_error:
        fallback = (
            f"using cached status from {beach_status['recorded_at'].max():%Y-%m-%d}"
            if beach_status is not None else "no cached status available"
        )
        problems.append(f"Beach scrape failed ({beach_error}); {fallback}")
    else:
        log.info(f"Beach status last updated by the city: {beach_status['updated_at'].max()}")

    log.info("Pipeline complete")
    return problems


def report(problems: list[str]) -> None:
    """
    Surface problems on the GitHub Actions run page: one error annotation
    each, plus a list in the job summary. Outside Actions the annotations
    are just printed lines.
    """
    if not problems:
        return
    for p in problems:
        print(f"::error title=Pipeline problem::{p}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("## Pipeline problems\n\n" + "".join(f"- {p}\n" for p in problems))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the daily HAB forecast pipeline.")
    parser.add_argument(
        "--write-data", type=_str_to_bool, default=True, metavar="true|false",
        help="save fetched data, features and predictions to data/ (default: true). "
             "Pass false to test a run without changing any files.",
    )
    args = parser.parse_args()

    problems: list[str] = []
    try:
        main(write=args.write_data, problems=problems)
    except Exception as e:
        log.exception("Pipeline crashed")
        problems.append(f"Pipeline crashed: {type(e).__name__}: {e}")

    report(problems)
    if problems:
        log.error(f"Pipeline finished with {len(problems)} problem(s)")
        sys.exit(1)
