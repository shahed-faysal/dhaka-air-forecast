"""Download hourly air quality and weather data from Open-Meteo (free, no API key).

Usage:
    python -m src.fetch_data            # full history for all cities -> data/history.parquet
"""
from __future__ import annotations

import time
from datetime import date, timedelta

import pandas as pd
import requests

from .config import AIR_VARS, CITIES, DATA_DIR, HISTORY_START, TIMEZONE, WEATHER_VARS

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def _get_hourly(url: str, params: dict, retries: int = 4) -> pd.DataFrame:
    """Call an Open-Meteo endpoint and return its hourly block as a DataFrame."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            hourly = response.json()["hourly"]
            frame = pd.DataFrame(hourly)
            frame["time"] = pd.to_datetime(frame["time"])
            return frame
        except (requests.RequestException, KeyError, ValueError) as error:
            last_error = error
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo request failed: {url}") from last_error


def fetch_history(city: str, start: str, end: str) -> pd.DataFrame:
    """Hourly air quality + observed weather for one city between two dates."""
    lat, lon = CITIES[city]
    base = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
            "timezone": TIMEZONE}
    air = _get_hourly(AIR_URL, {**base, "hourly": ",".join(AIR_VARS)})
    weather = _get_hourly(ARCHIVE_URL, {**base, "hourly": ",".join(WEATHER_VARS)})
    frame = air.merge(weather, on="time", how="inner")
    frame.insert(0, "city", city)
    return frame


def fetch_live(city: str, past_days: int = 10, forecast_days: int = 4) -> pd.DataFrame:
    """Recent air quality plus recent and forecast weather, for making a live forecast.

    PM2.5 is kept only up to the current hour; weather rows continue into the future.
    """
    lat, lon = CITIES[city]
    base = {"latitude": lat, "longitude": lon, "timezone": TIMEZONE,
            "past_days": past_days, "forecast_days": forecast_days}
    air = _get_hourly(AIR_URL, {**base, "hourly": ",".join(AIR_VARS)})
    weather = _get_hourly(FORECAST_URL, {**base, "hourly": ",".join(WEATHER_VARS)})
    frame = weather.merge(air, on="time", how="left")
    now = pd.Timestamp.now(tz=TIMEZONE).tz_localize(None).floor("h")
    frame.loc[frame["time"] > now, AIR_VARS] = float("nan")
    frame.insert(0, "city", city)
    return frame


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    # The weather archive lags a few days behind, so stop a week before today.
    end = (date.today() - timedelta(days=7)).isoformat()
    frames = []
    for city in CITIES:
        print(f"Downloading {city}: {HISTORY_START} -> {end}")
        frames.append(fetch_history(city, HISTORY_START, end))
        time.sleep(1)
    history = pd.concat(frames, ignore_index=True)
    path = DATA_DIR / "history.parquet"
    history.to_parquet(path, index=False)
    print(f"Saved {len(history):,} rows to {path}")
    print(history.groupby("city")["pm2_5"].agg(["count", "mean", "max"]).round(1))


if __name__ == "__main__":
    main()
