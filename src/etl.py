import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/weather_history.parquet")
USGS_HISTORY_PATH = Path("data/usgs_history.parquet")
LOCAL_TZ = "America/New_York"


def _to_local(df: pd.DataFrame) -> pd.Series:
    """
    Convert Open-Meteo `datetime` to tz-aware local time.

    `datetime` is wall-clock time at one fixed offset per pull
    (`utc_offset_seconds`), even when the 7 days span a DST change, so
    subtracting that offset gives exact UTC.
    """
    utc = pd.to_datetime(df["datetime"]) - pd.to_timedelta(df["utc_offset_seconds"], unit="s")
    return utc.dt.tz_localize("UTC").dt.tz_convert(LOCAL_TZ)


def transform(df: pd.DataFrame) -> pd.DataFrame:

    historical_df = pd.read_parquet(DATA_PATH) if DATA_PATH.exists() else pd.DataFrame()

    historical_df = (
        historical_df
        .sort_values("fetched_at", ascending=False)
        .drop_duplicates(subset=["datetime", "latitude", "longitude"], keep="first")
        .loc[lambda df: _to_local(df) > pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=4)]
        .sort_values("datetime")
        .reset_index(drop=True)
    )

    daily_avg = (
        pd.concat([historical_df, df], ignore_index=True)
        .sort_values("fetched_at", ascending=False)
        .drop_duplicates(subset=["datetime", "latitude", "longitude"], keep="first")
        .assign(
            datetime_local=_to_local,
            date=lambda df: df.datetime_local.dt.date
            )
        .groupby('date')[['temp_f',
                        'wind_speed_mph',
                        'shortwave_radiation',
                        'direct_normal_irr',
                        'diffuse_radiation',
                        ]]
        .mean()
        .shift(1)  # shift by 1 day
        .rename(columns={'temp_f': 'prior_day_temp', 
                        'wind_speed_mph': 'prior_day_wind_speed',
                        'shortwave_radiation': 'prior_day_shortwave_radiation',
                        'direct_normal_irr': 'prior_day_direct_normal_irradiance',
                        'diffuse_radiation': 'prior_day_diffuse_radiation'})
    )

    weather_transformed = (
        df.copy()
        .assign(
            datetime=lambda df: pd.to_datetime(df["datetime"]),
            datetime_local=_to_local,
            date=lambda df: df.datetime_local.dt.date,
            year=lambda df: df.datetime_local.dt.year,
            month=lambda df: df.datetime_local.dt.month,
            day_number=lambda df: df.datetime_local.dt.day_of_year,
            # 1-day rolling mean, sum, and median based on discretion
            rolling_temperature_24h=lambda df: df["temp_f"].transform(
                        lambda x: x.rolling(window=24, min_periods=1).mean()
                        ),
            rolling_precipitation_24h=lambda df: df["precipitation_in"].transform(
                        lambda x: x.rolling(window=24, min_periods=1).sum()
                        ),
            rolling_wind_direction_24h=lambda df: df["wind_direction_deg"].transform(
                        lambda x: x.rolling(window=24, min_periods=1).median()
                        ),
            rolling_wind_speed_24h=lambda df: df["wind_speed_mph"].transform(
                lambda x: x.rolling(window=24, min_periods=1).mean()
                ),
            # 3-day rolling mean, sum, and median based on discretion
            rolling_temperature_72h=lambda df: df["temp_f"].transform(
                        lambda x: x.rolling(window=72, min_periods=1).mean()
                        ),
            rolling_precipitation_72h=lambda df: df["precipitation_in"].transform(
                        lambda x: x.rolling(window=72, min_periods=1).sum()
                        ),
            rolling_wind_direction_72h=lambda df: df["wind_direction_deg"].transform(
                        lambda x: x.rolling(window=72, min_periods=1).median()
                        ),
            rolling_wind_speed_72h=lambda df: df["wind_speed_mph"].transform(
                lambda x: x.rolling(window=72, min_periods=1).mean()
                ),
        )
        .merge(daily_avg, on='date', how='left')
    )
    
    return weather_transformed


def load_to_parquet(new_data: pd.DataFrame) -> float:
    """
    Append new forecast rows to the historical Parquet file.

    Deduplication key: (datetime, latitude, longitude, fetched_at)
    ─ This prevents the same pipeline run from writing twice,
      but intentionally KEEPS multiple forecasts for the same
      datetime that were pulled on different days.

    Over time the Parquet file will look like:
      datetime            fetched_at           temp_f  ...
      2026-07-04 14:00    2026-07-01 08:00     82.1
      2026-07-04 14:00    2026-07-02 08:00     81.4   ← same hour, different pull
      2026-07-04 14:00    2026-07-03 08:00     83.0
      2026-07-04 14:00    2026-07-04 08:00     82.8   ← actual day-of forecast
    """
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Drop derived columns that don't belong in raw history
    derived_cols = [c for c in new_data.columns if c not in [
        "datetime", "temp_f", "relative_humidity_pct", "precipitation_in",
        "wind_speed_mph", "wind_direction_deg", "cloud_cover_pct",
        "shortwave_radiation", "direct_normal_irr", "diffuse_radiation",
        "uv_index", "fetched_at", "latitude", "longitude",
        "utc_offset_seconds", "timezone_abbrev"
    ]]
    raw_data = new_data.drop(columns=derived_cols, errors="ignore")

    if DATA_PATH.exists():
        existing = pd.read_parquet(DATA_PATH)
        combined = pd.concat([existing, raw_data], ignore_index=True)
    else:
        combined = raw_data.copy()

    before = len(combined)
    combined = (
        combined
        # Only drop true exact duplicates (same pull, same row)
        .drop_duplicates(subset=["datetime", "latitude", "longitude", "fetched_at"])
        .sort_values(["datetime", "fetched_at"])
        .reset_index(drop=True)
    )
    after = len(combined)

    combined.to_parquet(DATA_PATH, index=False)
    print(
        f"[ETL] +{after - (before - len(raw_data))} new rows appended | "
        f"{after} total rows | {DATA_PATH}"
    )
    return after


def load_usgs_to_parquet(latest: pd.DataFrame) -> int:
    """
    Append the latest USGS readings to the USGS history Parquet file.

    Deduplication key: (site, parameter_code, datetime). A sensor that has
    not reported since the last run returns the same reading, so it is not
    stored twice.
    """
    if latest.empty:
        return len(pd.read_parquet(USGS_HISTORY_PATH)) if USGS_HISTORY_PATH.exists() else 0

    USGS_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if USGS_HISTORY_PATH.exists():
        combined = pd.concat([pd.read_parquet(USGS_HISTORY_PATH), latest], ignore_index=True)
    else:
        combined = latest.copy()

    before = len(combined) - len(latest)
    combined = (
        combined
        .sort_values("fetched_at")
        .drop_duplicates(subset=["site", "parameter_code", "datetime"], keep="first")
        .sort_values(["column", "datetime"])
        .reset_index(drop=True)
    )
    combined.to_parquet(USGS_HISTORY_PATH, index=False)
    print(f"[ETL] +{len(combined) - before} new USGS rows | "
          f"{len(combined)} total rows | {USGS_HISTORY_PATH}")
    return len(combined)


# ── Helpers (unchanged)───────────────────────────────────────────────────────

def _deg_to_cardinal(deg: float) -> str:
    if pd.isna(deg): return "N/A"
    directions = ["N","NNE","NE","ENE","E","ESE","SE","SSE",
                  "S","SSW","SW","WSW","W","WNW","NW","NNW"]
    return directions[round(deg / 22.5) % 16]

def _uv_risk_label(uv: float) -> str:
    if pd.isna(uv): return "Unknown"
    if uv < 3:      return "Low"
    if uv < 6:      return "Moderate"
    if uv < 8:      return "High"
    if uv < 11:     return "Very High"
    return "Extreme"

def _heat_index_f(t: float, rh: float) -> float:
    hi = (-42.379 + 2.04901523*t + 10.14333127*rh
          - 0.22475541*t*rh - 6.83783e-3*t**2
          - 5.481717e-2*rh**2 + 1.22874e-3*t**2*rh
          + 8.5282e-4*t*rh**2 - 1.99e-6*t**2*rh**2)
    return round(hi, 1)

def _wind_chill_f(t: float, ws: float) -> float:
    if t > 50 or ws < 3: return round(t, 1)
    wc = (35.74 + 0.6215*t - 35.75*(ws**0.16) + 0.4275*t*(ws**0.16))
    return round(wc, 1)
