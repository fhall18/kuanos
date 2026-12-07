"""
USGS data fetcher for Burlington, VT HAB risk modeling.

Uses the USGS Water Data OGC API (https://api.waterdata.usgs.gov/ogcapi/v0/).
The legacy waterservices.usgs.gov endpoints shut down February 22, 2027.

Sites
-----
  USGS-04290500  Winooski River near Essex Junction, VT  discharge (00060)
  USGS-04294500  Lake Champlain at Burlington, VT        water temperature (00010)
                                                         lake elevation (62614 NGVD29 or 62615 NAVD88)

Specific conductance (00095) at the lake gage was discontinued after
2026-09-30, so it is not fetched.

Public functions
----------------
  fetch_usgs_latest()     newest 15-minute reading per series (pipeline)
  fetch_usgs_daily()      daily means, one wide table (model training)
  discover_time_series()  what a site records, with date ranges (debugging)

Set USGS_API_KEY to raise the hourly rate limit
(sign up at https://api.waterdata.usgs.gov/signup/).
"""

from __future__ import annotations

import os
from datetime import date, datetime, timezone

import pandas as pd
import requests

from src.fetch_weather import _make_session

API_BASE = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
API_KEY = os.environ.get("USGS_API_KEY")  # optional
LOCAL_TZ = "America/New_York"

WINOOSKI = "USGS-04290500"
LAKE = "USGS-04294500"

# (site, column name, candidate parameter codes in order of preference)
# Elevation lists two codes because USGS is moving lake gages from the
# NGVD29 datum (62614) to NAVD88 (62615). The first code with data wins.
SERIES = [
    (WINOOSKI, "discharge_cfs", ["00060"]),
    (LAKE,     "lake_temp_c",   ["00010"]),
    (LAKE,     "lake_elev_ft",  ["62614", "62615"]),
]

PAGE_LIMIT = 10000  # rows per request; _fetch_all follows "next" links
TIMEOUT = (10, 120)  # (connect, read) seconds


# ── HTTP helpers ──────────────────────────────────────────────────────────────

def _session() -> requests.Session:
    """Retrying session (see fetch_weather._make_session) with USGS headers."""
    session = _make_session(retries=3, backoff_factor=2.0)
    session.headers["Accept"] = "application/geo+json, application/json"
    if API_KEY:
        session.headers["X-Api-Key"] = API_KEY
    return session


def _get(session: requests.Session, url: str, params: dict | None = None) -> dict:
    try:
        response = session.get(url, params=params, timeout=TIMEOUT)
        response.raise_for_status()
    except requests.exceptions.ConnectTimeout:
        raise RuntimeError(
            "Could not connect to api.waterdata.usgs.gov. Check your network or VPN."
        )
    except requests.exceptions.ReadTimeout:
        raise RuntimeError(
            "Connected to api.waterdata.usgs.gov but the response took too long. "
            "Try again; the API may be under load."
        )
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(f"Network error reaching api.waterdata.usgs.gov: {e}")
    return response.json()


def _fetch_all(session: requests.Session, collection: str, params: dict) -> list[dict]:
    """Fetch every feature from a collection, following pagination links."""
    url = f"{API_BASE}/{collection}/items"
    query = {"f": "json", "limit": PAGE_LIMIT, "skipGeometry": "true", **params}
    rows: list[dict] = []

    data = _get(session, url, query)
    while True:
        rows.extend(f.get("properties", {}) for f in data.get("features", []))
        next_link = next(
            (l["href"] for l in data.get("links", []) if l.get("rel") == "next"),
            None,
        )
        if not next_link:
            return rows
        data = _get(session, next_link)  # next link already carries the query


def _interval(start: str | date, end: str | date | None) -> str:
    """RFC 3339 interval for the `time` parameter; open-ended if end is None."""
    start_s = start.isoformat() if isinstance(start, date) else start
    end_s = (end.isoformat() if isinstance(end, date) else end) if end else ".."
    return f"{start_s}/{end_s}"


# ── Latest readings (pipeline) ────────────────────────────────────────────────

def fetch_usgs_latest() -> pd.DataFrame:
    """
    Newest 15-minute reading for every configured series, one row each.

    Columns: datetime (UTC, tz-naive), datetime_local, site, column,
    parameter_code, value, unit, age_hours, fetched_at.
    A large age_hours means the sensor has gone quiet.
    """
    session = _session()
    now = datetime.now(timezone.utc)
    out = []

    for site, col, codes in SERIES:
        for code in codes:
            rows = _fetch_all(session, "latest-continuous", {
                "monitoring_location_id": site,
                "parameter_code": code,
            })
            if not rows:
                continue
            # A site can hold more than one series per code; keep the newest
            r = max(rows, key=lambda row: pd.to_datetime(row["time"], utc=True))
            ts = pd.to_datetime(r["time"], utc=True)
            out.append({
                "datetime":       ts.tz_convert(None),
                "datetime_local": ts.tz_convert(LOCAL_TZ),
                "site":           site,
                "column":         col,
                "parameter_code": code,
                "value":          pd.to_numeric(r.get("value"), errors="coerce"),
                "unit":           r.get("unit_of_measure"),
                "age_hours":      round((now - ts.to_pydatetime()).total_seconds() / 3600, 1),
                "fetched_at":     now.isoformat(),
            })
            break  # first code that returns data wins

    return pd.DataFrame(out)


# ── Daily history (training) ──────────────────────────────────────────────────

def _resolve_code(session: requests.Session, site: str, candidates: list[str],
                  start: str, end: str | None) -> str | None:
    """Return the first candidate parameter code with daily data in the window."""
    if len(candidates) == 1:
        return candidates[0]
    for code in candidates:
        data = _get(session, f"{API_BASE}/daily/items", {
            "f": "json",
            "skipGeometry": "true",
            "monitoring_location_id": site,
            "parameter_code": code,
            "statistic_id": "00003",
            "time": _interval(start, end),
            "limit": 1,
        })
        if data.get("features"):
            return code
    return None


def fetch_usgs_daily(start: str = "2016-01-01", end: str | None = None) -> pd.DataFrame:
    """
    Daily means for every configured series, joined into one wide table.
    Columns: date (tz-naive, local calendar day), discharge_cfs, lake_temp_c, lake_elev_ft.
    """
    session = _session()
    frames = []

    for site, col, codes in SERIES:
        code = _resolve_code(session, site, codes, start, end)
        if code is None:
            print(f"  ✗ {col}: no daily data for codes {codes}")
            continue
        rows = _fetch_all(session, "daily", {
            "monitoring_location_id": site,
            "parameter_code": code,
            "statistic_id": "00003",  # daily mean
            "time": _interval(start, end),
        })
        if not rows:
            print(f"  ✗ {col} [{code}]: no daily data")
            continue
        df = (
            pd.DataFrame(rows)
            .assign(
                date=lambda d: pd.to_datetime(d["time"]).dt.tz_localize(None).dt.normalize(),
                value=lambda d: pd.to_numeric(d["value"], errors="coerce"),
            )
            .sort_values("date")
            .drop_duplicates("date")
        )
        print(f"  ✓ {col} [{code}]: {len(df):,} days, "
              f"{df['date'].min().date()} → {df['date'].max().date()}")
        frames.append(df.set_index("date")["value"].rename(col))

    if not frames:
        return pd.DataFrame()
    wide = pd.concat(frames, axis=1).sort_index()
    wide.index.name = "date"
    return wide.reset_index()


# ── Discovery (debugging) ─────────────────────────────────────────────────────

def discover_time_series(site: str) -> pd.DataFrame:
    """
    List every time series a site records, with its date range.
    Run this when a parameter goes quiet to see whether it was discontinued
    or moved to a new parameter code.
    """
    rows = _fetch_all(_session(), "time-series-metadata", {"monitoring_location_id": site})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    keep = [c for c in [
        "parameter_code", "parameter_name", "statistic_id", "computation_period_identifier",
        "unit_of_measure", "begin", "end", "last_modified",
    ] if c in df.columns]
    return df[keep].sort_values(keep[:2]).reset_index(drop=True)
