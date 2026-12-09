"""Turn an hourly city table into model rows.

One row = one (start time, hours ahead) pair. The same function is used for
training and for the live forecast, so both always see identical features.

What the model is allowed to know at start time t:
  * PM2.5 and other pollutants up to t
  * weather for the target hour t+h (a weather forecast when live)
  * calendar facts about the target hour
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CITIES, MAX_HORIZON, TARGET, WEATHER_VARS

PM_LAGS = [1, 2, 3, 6, 12, 24, 48, 72]
HISTORY_NEEDED = 96  # hours of past data needed before a start time

CITY_CODES = {city: code for code, city in enumerate(CITIES)}

FEATURES = (
    ["city_code", "horizon", "pm_now"]
    + [f"pm_lag_{k}" for k in PM_LAGS]
    + ["pm_mean_6", "pm_mean_24", "pm_mean_72", "pm_std_24", "pm_change_1", "pm_change_24",
       "pm_same_hour_last_day", "pm10_now", "no2_now", "ozone_now",
       "rain_last_24", "wind_now"]
    + [f"target_{name}" for name in
       ["temperature", "humidity", "rain", "wind_speed", "wind_sin", "wind_cos", "pressure"]]
    + ["target_rain_next_6",
       "hour_sin", "hour_cos", "year_sin", "year_cos", "day_of_week"]
)


def regular_hourly(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort by time and fill any missing hours with empty rows."""
    frame = frame.drop_duplicates("time").set_index("time").sort_index()
    full = pd.date_range(frame.index[0], frame.index[-1], freq="h")
    return frame.reindex(full).rename_axis("time").reset_index()


def make_rows(frame: pd.DataFrame, city: str, origins: np.ndarray,
              max_horizon: int = MAX_HORIZON, min_horizon: int = 1) -> pd.DataFrame:
    """Build one row per (origin, horizon).

    frame   : regular hourly table for one city (see regular_hourly)
    origins : row positions in `frame` to forecast from
    Returns the feature columns plus origin_time, target_time, y (NaN if unknown),
    and the two baseline forecasts.
    """
    n = len(frame)
    pm = frame[TARGET].to_numpy(dtype="float64")
    series = pd.Series(pm)
    mean_6 = series.rolling(6, min_periods=3).mean().to_numpy()
    mean_24 = series.rolling(24, min_periods=12).mean().to_numpy()
    mean_72 = series.rolling(72, min_periods=36).mean().to_numpy()
    std_24 = series.rolling(24, min_periods=12).std().to_numpy()
    rain = frame["precipitation"].to_numpy(dtype="float64")
    rain_24 = pd.Series(rain).rolling(24, min_periods=1).sum().to_numpy()
    # rain in the 6 hours starting at each hour
    rain_next_6 = pd.Series(rain[::-1]).rolling(6, min_periods=1).sum().to_numpy()[::-1]

    origins = np.asarray(origins)
    origins = origins[origins >= HISTORY_NEEDED]
    horizons = np.arange(min_horizon, max_horizon + 1)
    o = np.repeat(origins, len(horizons))
    h = np.tile(horizons, len(origins))
    t = o + h
    keep = t < n
    o, h, t = o[keep], h[keep], t[keep]

    times = frame["time"].to_numpy()
    target_time = pd.DatetimeIndex(times[t])
    out = pd.DataFrame({
        "city": city,
        "origin_time": times[o],
        "target_time": target_time,
        "y": pm[t],
        "city_code": CITY_CODES[city],
        "horizon": h,
        "pm_now": pm[o],
    })
    for k in PM_LAGS:
        out[f"pm_lag_{k}"] = pm[o - k]
    out["pm_mean_6"] = mean_6[o]
    out["pm_mean_24"] = mean_24[o]
    out["pm_mean_72"] = mean_72[o]
    out["pm_std_24"] = std_24[o]
    out["pm_change_1"] = pm[o] - pm[o - 1]
    out["pm_change_24"] = pm[o] - pm[o - 24]
    # last known value at the same clock hour as the target
    days_back = np.ceil(h / 24).astype(int) * 24
    out["pm_same_hour_last_day"] = pm[t - days_back]
    out["pm10_now"] = frame["pm10"].to_numpy(dtype="float64")[o]
    out["no2_now"] = frame["nitrogen_dioxide"].to_numpy(dtype="float64")[o]
    out["ozone_now"] = frame["ozone"].to_numpy(dtype="float64")[o]
    out["rain_last_24"] = rain_24[o]
    out["wind_now"] = frame["wind_speed_10m"].to_numpy(dtype="float64")[o]

    weather = {name: frame[name].to_numpy(dtype="float64") for name in WEATHER_VARS}
    direction = np.deg2rad(weather["wind_direction_10m"][t])
    out["target_temperature"] = weather["temperature_2m"][t]
    out["target_humidity"] = weather["relative_humidity_2m"][t]
    out["target_rain"] = weather["precipitation"][t]
    out["target_wind_speed"] = weather["wind_speed_10m"][t]
    out["target_wind_sin"] = np.sin(direction)
    out["target_wind_cos"] = np.cos(direction)
    out["target_pressure"] = weather["surface_pressure"][t]
    out["target_rain_next_6"] = rain_next_6[t]

    hour = target_time.hour.to_numpy()
    day = target_time.dayofyear.to_numpy()
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["year_sin"] = np.sin(2 * np.pi * day / 365.25)
    out["year_cos"] = np.cos(2 * np.pi * day / 365.25)
    out["day_of_week"] = target_time.dayofweek.to_numpy()

    # Simple forecasts to beat
    out["baseline_persistence"] = out["pm_now"]
    out["baseline_same_hour"] = out["pm_same_hour_last_day"]
    return out
