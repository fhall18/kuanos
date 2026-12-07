"""
Daily forecasts of the USGS features (Winooski discharge, lake temperature,
lake elevation) from weather and calendar features.

How the model works
-------------------
Each target gets one LightGBM model. A row is (forecast day d, horizon h):
the model sees the weather on d, recent rolling weather, the day of year,
the horizon, and the last observed value h days before d (the "anchor").
It predicts the change from the anchor. Without the anchor, slow-moving
series such as lake elevation cannot be predicted from weather alone, and
predicting the change also absorbs datum offsets (NGVD29 vs NAVD88).
Discharge is modelled in log1p space because storm peaks are skewed.

The models train on observed weather and run on forecast weather, so error
grows with horizon faster than the validation numbers suggest.

Usage
-----
  python -m src.forecast_usgs train            # fetch USGS history if needed, train, save
  python -m src.forecast_usgs train --refresh  # re-download USGS history first

The pipeline calls run_usgs_forecast().
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

TRAINING_WEATHER_PATH = Path("data/btv_weather_data_2016_2025.parquet")
USGS_DAILY_PATH       = Path("data/usgs_daily_history.parquet")
WEATHER_HISTORY_PATH  = Path("data/weather_history.parquet")
FORECAST_PATH         = Path("data/usgs_forecast.parquet")
MODEL_DIR             = Path("model")
CONFIG_PATH           = MODEL_DIR / "config_usgs.json"

TRAIN_START      = "2016-01-01"
VALIDATION_START = "2025-01-01"  # hold out the last year to report skill
MAX_HORIZON      = 8             # days; covers a 7-day forecast from a reading taken yesterday
MIN_HOURS_PER_DAY = 20           # drop partial days at the edges of the weather data
LOOKBACK_DAYS    = 30            # weather history needed for rolling features at inference

# target column -> model in log1p space?
TARGETS = {
    "discharge_cfs": True,
    "lake_temp_c":   False,
    "lake_elev_ft":  False,
}

FEATURES = [
    # weather on the forecast day
    "temp_mean", "temp_max", "temp_min", "precip_sum", "wind_mean",
    "cloud_mean", "rh_mean", "sw_sum",
    # recent weather
    "precip_3d", "precip_7d", "precip_14d", "temp_mean_7d", "temp_mean_14d", "sw_sum_7d",
    # calendar
    "doy_sin", "doy_cos", "month",
    # anchor
    "horizon", "anchor_value", "precip_since_anchor", "temp_since_anchor",
]

LGB_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 42,
    "verbose": -1,
}

# Open-Meteo archive column names -> the names fetch_weather uses
_HISTORICAL_RENAME = {
    "temperature_2m":       "temp_f",
    "relative_humidity_2m": "relative_humidity_pct",
    "precipitation":        "precipitation_in",
    "wind_speed_10m":       "wind_speed_mph",
    "cloud_cover":          "cloud_cover_pct",
}


def _model_path(target: str) -> Path:
    return MODEL_DIR / f"usgs_{target}_model.txt"


def _to_model_space(values, log: bool):
    return np.log1p(np.clip(values, 0, None)) if log else values


def _from_model_space(values, log: bool):
    return np.expm1(values) if log else values


# ── Features ──────────────────────────────────────────────────────────────────

def daily_weather(hourly: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate hourly weather to one row per local calendar day, then add
    rolling and calendar features. `datetime` must be Open-Meteo local wall
    time (what fetch_weather returns with timezone=auto).
    Returns a frame indexed by date with a continuous daily index.
    """
    daily = (
        hourly
        .assign(date=lambda d: pd.to_datetime(d["datetime"]).dt.normalize())
        .groupby("date")
        .agg(
            temp_mean=("temp_f", "mean"),
            temp_max=("temp_f", "max"),
            temp_min=("temp_f", "min"),
            precip_sum=("precipitation_in", "sum"),
            wind_mean=("wind_speed_mph", "mean"),
            cloud_mean=("cloud_cover_pct", "mean"),
            rh_mean=("relative_humidity_pct", "mean"),
            sw_sum=("shortwave_radiation", "sum"),
            n_hours=("temp_f", "count"),
        )
        .loc[lambda d: d["n_hours"] >= MIN_HOURS_PER_DAY]
        .drop(columns="n_hours")
        .asfreq("D")  # gaps become NaN rows so rolling windows count days, not rows
    )

    daily["precip_3d"]     = daily["precip_sum"].rolling(3).sum()
    daily["precip_7d"]     = daily["precip_sum"].rolling(7).sum()
    daily["precip_14d"]    = daily["precip_sum"].rolling(14).sum()
    daily["temp_mean_7d"]  = daily["temp_mean"].rolling(7).mean()
    daily["temp_mean_14d"] = daily["temp_mean"].rolling(14).mean()
    daily["sw_sum_7d"]     = daily["sw_sum"].rolling(7).sum()

    doy = daily.index.dayofyear
    daily["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    daily["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    daily["month"]   = daily.index.month
    daily.index.name = "date"
    return daily


def _supervised(weather_d: pd.DataFrame, y: pd.Series, log: bool) -> pd.DataFrame:
    """One row per (day, horizon) with the anchor h days earlier and the change as target."""
    y = _to_model_space(y.reindex(weather_d.index), log)
    frames = []
    for h in range(1, MAX_HORIZON + 1):
        f = weather_d.copy()
        f["horizon"] = h
        f["anchor_value"] = y.shift(h)
        # weather over the days after the anchor, up to and including d
        f["precip_since_anchor"] = weather_d["precip_sum"].rolling(h).sum()
        f["temp_since_anchor"] = weather_d["temp_mean"].rolling(h).mean()
        f["target_delta"] = y - f["anchor_value"]
        frames.append(f)
    return pd.concat(frames).dropna(subset=["anchor_value", "target_delta"])


# ── Training ──────────────────────────────────────────────────────────────────

def _check_units(hourly: pd.DataFrame) -> None:
    """Fail fast if the archive file was not pulled in °F and inches."""
    temp_max = hourly["temp_f"].max()
    if temp_max < 60:
        raise ValueError(f"Training temperature max is {temp_max:.1f}; looks like °C, expected °F.")
    years = pd.to_datetime(hourly["datetime"]).dt.year.nunique()
    annual_precip = hourly["precipitation_in"].sum() / max(years, 1)
    if annual_precip > 150:
        raise ValueError(f"Training precipitation is {annual_precip:.0f}/year; looks like mm, expected inches.")


def _load_training_weather() -> pd.DataFrame:
    hourly = (
        pd.read_parquet(TRAINING_WEATHER_PATH)
        .rename(columns=_HISTORICAL_RENAME)
        # `time` is Open-Meteo's raw local wall time, matching live `datetime`
        .assign(datetime=lambda d: pd.to_datetime(d["time"]))
    )
    _check_units(hourly)
    return hourly


def _load_usgs_daily(refresh: bool) -> pd.DataFrame:
    if USGS_DAILY_PATH.exists() and not refresh:
        return pd.read_parquet(USGS_DAILY_PATH)
    from src.fetch_usgs import fetch_usgs_daily
    print("[USGS] Downloading daily history")
    df = fetch_usgs_daily(start=TRAIN_START)
    if df.empty:
        raise RuntimeError("USGS returned no daily history")
    df.to_parquet(USGS_DAILY_PATH, index=False)
    return df


def train(refresh: bool = False) -> dict:
    usgs = _load_usgs_daily(refresh).set_index("date")
    weather_d = daily_weather(_load_training_weather())
    split = pd.Timestamp(VALIDATION_START)

    config = {
        "features": FEATURES,
        "max_horizon": MAX_HORIZON,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "train_range": [str(weather_d.index.min().date()), str(weather_d.index.max().date())],
        "targets": {},
    }

    for target, log in TARGETS.items():
        if target not in usgs.columns:
            print(f"[USGS] ✗ {target}: not in USGS history, skipped")
            continue

        data = _supervised(weather_d, usgs[target], log)
        tr, va = data[data.index < split], data[data.index >= split]
        if tr.empty or va.empty:
            print(f"[USGS] ✗ {target}: not enough data either side of {VALIDATION_START}")
            continue

        booster = lgb.train(
            LGB_PARAMS,
            lgb.Dataset(tr[FEATURES], tr["target_delta"]),
            num_boost_round=3000,
            valid_sets=[lgb.Dataset(va[FEATURES], va["target_delta"])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        best = booster.best_iteration

        # Skill on the held-out year, in original units, against "no change"
        actual  = _from_model_space(va["anchor_value"] + va["target_delta"], log)
        model   = _from_model_space(va["anchor_value"] + booster.predict(va[FEATURES], num_iteration=best), log)
        persist = _from_model_space(va["anchor_value"], log)
        mae_model   = float(np.mean(np.abs(model - actual)))
        mae_persist = float(np.mean(np.abs(persist - actual)))
        print(f"[USGS] {target}: validation MAE {mae_model:.3f} "
              f"vs persistence {mae_persist:.3f} | {best} trees")

        # Refit on every year with the tree count chosen above
        final = lgb.train(LGB_PARAMS, lgb.Dataset(data[FEATURES], data["target_delta"]),
                          num_boost_round=best)
        MODEL_DIR.mkdir(exist_ok=True)
        final.save_model(str(_model_path(target)))

        config["targets"][target] = {
            "log": log,
            "num_trees": best,
            "validation_mae": round(mae_model, 4),
            "persistence_mae": round(mae_persist, 4),
        }

    CONFIG_PATH.write_text(json.dumps(config, indent=2))
    print(f"[USGS] Saved {len(config['targets'])} models and {CONFIG_PATH}")
    return config


# ── Inference ─────────────────────────────────────────────────────────────────

def _load_models() -> tuple[dict, dict]:
    if not CONFIG_PATH.exists():
        print("[USGS] No forecast models found; run `python -m src.forecast_usgs train`")
        return {}, {}
    config = json.loads(CONFIG_PATH.read_text())
    models = {
        t: lgb.Booster(model_file=str(_model_path(t)))
        for t in config["targets"]
        if _model_path(t).exists()
    }
    print(f"[USGS] {len(models)} forecast models loaded | trained at {config.get('trained_at')}")
    return models, config


def _recent_hourly_weather(forecast: pd.DataFrame) -> pd.DataFrame:
    """Past weather from weather_history plus the new forecast, newest pull per hour."""
    frames = [forecast]
    if WEATHER_HISTORY_PATH.exists():
        frames.insert(0, pd.read_parquet(WEATHER_HISTORY_PATH))
    df = pd.concat(frames, ignore_index=True).assign(
        datetime=lambda d: pd.to_datetime(d["datetime"]),
        fetched_at=lambda d: pd.to_datetime(d["fetched_at"], utc=True, format="ISO8601"),
    )
    cutoff = df["datetime"].max() - pd.Timedelta(days=LOOKBACK_DAYS)
    return (
        df.loc[df["datetime"] >= cutoff]
        .sort_values("fetched_at", ascending=False)
        .drop_duplicates(subset=["datetime"], keep="first")
        .sort_values("datetime")
        .reset_index(drop=True)
    )


def forecast_usgs(weather_forecast: pd.DataFrame, latest_usgs: pd.DataFrame) -> pd.DataFrame:
    """
    Daily forecast for each USGS target, from the day after its latest reading
    to the end of the weather forecast (at most MAX_HORIZON days).

    weather_forecast: output of fetch_weather_forecast
    latest_usgs:      output of fetch_usgs_latest
    """
    models, config = _load_models()
    if not models or latest_usgs.empty:
        return pd.DataFrame()

    features = config["features"]
    max_h = config["max_horizon"]
    weather_d = daily_weather(_recent_hourly_weather(weather_forecast))
    predicted_at = pd.Timestamp.now(tz="UTC").isoformat()
    out = []

    for target, booster in models.items():
        obs = latest_usgs.loc[latest_usgs["column"] == target]
        if obs.empty or pd.isna(obs["value"].iloc[0]):
            print(f"[USGS] ✗ {target}: no latest reading, skipped")
            continue
        obs = obs.iloc[0]
        log = config["targets"][target]["log"]

        anchor_date = pd.Timestamp(obs["datetime_local"]).tz_localize(None).normalize()
        anchor = _to_model_space(obs["value"], log)

        after = weather_d.loc[weather_d.index > anchor_date]
        rows = after.loc[after.index <= anchor_date + pd.Timedelta(days=max_h)].copy()
        if rows.empty:
            print(f"[USGS] ✗ {target}: latest reading {anchor_date.date()} is too old to forecast from")
            continue

        rows["horizon"] = (rows.index - anchor_date).days
        rows["anchor_value"] = anchor
        rows["precip_since_anchor"] = after["precip_sum"].cumsum().reindex(rows.index)
        rows["temp_since_anchor"] = after["temp_mean"].expanding().mean().reindex(rows.index)

        delta = booster.predict(rows[features])
        out.append(pd.DataFrame({
            "date":            rows.index,
            "column":          target,
            "site":            obs["site"],
            "parameter_code":  obs["parameter_code"],
            "horizon_days":    rows["horizon"].to_numpy(),
            "anchor_value":    obs["value"],
            "anchor_time":     obs["datetime_local"],
            "predicted_value": _from_model_space(anchor + delta, log),
            "predicted_at":    predicted_at,
        }))

    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def run_usgs_forecast(weather_forecast: pd.DataFrame, latest_usgs: pd.DataFrame,
                      write: bool = True) -> int:
    """
    Forecast the USGS targets and append to data/usgs_forecast.parquet. Returns row count.
    With write=False, print the forecast instead of saving it.
    """
    forecast = forecast_usgs(weather_forecast, latest_usgs)
    if forecast.empty:
        return 0
    if not write:
        print(forecast.to_string(index=False))
        return len(forecast)
    if FORECAST_PATH.exists():
        forecast = pd.concat([pd.read_parquet(FORECAST_PATH), forecast], ignore_index=True)
    forecast.to_parquet(FORECAST_PATH, index=False)
    return int((forecast["predicted_at"] == forecast["predicted_at"].iloc[-1]).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the USGS forecast models.")
    parser.add_argument("command", choices=["train"])
    parser.add_argument("--refresh", action="store_true",
                        help="re-download USGS daily history before training")
    args = parser.parse_args()
    train(refresh=args.refresh)
