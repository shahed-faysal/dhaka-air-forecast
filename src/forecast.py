"""Make a live 72-hour forecast for one city.

Usage:
    python -m src.forecast Dhaka
"""
from __future__ import annotations

import sys

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_DIR, TARGET
from .features import make_rows, regular_hourly
from .fetch_data import fetch_live
from .train import predict_groups


def load_bundle() -> dict:
    return joblib.load(MODEL_DIR / "model.joblib")


def live_forecast(city: str, bundle: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (recent history, forecast) for a city.

    history  : time, pm2_5 for the last days
    forecast : target_time, horizon, pred, pred_low, pred_high, plus target weather
    """
    bundle = bundle or load_bundle()
    frame = regular_hourly(fetch_live(city).drop(columns="city"))
    known = np.flatnonzero(frame[TARGET].notna().to_numpy())
    if len(known) == 0:
        raise RuntimeError(f"No recent PM2.5 data for {city}")
    origin = known[-1]
    # Short gaps in the recent readings are filled so the lag features exist.
    frame.loc[:origin, TARGET] = frame.loc[:origin, TARGET].interpolate(limit=6)

    rows = make_rows(frame, city, np.array([origin]))
    extra = rows["horizon"].map(bundle.get("widen", {})).fillna(0).to_numpy()
    pred = predict_groups(bundle["groups"], rows, "main")
    low = np.clip(predict_groups(bundle["groups"], rows, "low") - extra, 0, None)
    high = predict_groups(bundle["groups"], rows, "high") + extra

    forecast = pd.DataFrame({
        "target_time": rows["target_time"],
        "horizon": rows["horizon"],
        "pred": pred,
        "pred_low": np.minimum(low, pred),
        "pred_high": np.maximum(high, pred),
        "rain": rows["target_rain"],
        "wind_speed": rows["target_wind_speed"],
        "temperature": rows["target_temperature"],
    })
    history = frame.loc[:origin, ["time", TARGET]].dropna().reset_index(drop=True)
    return history, forecast


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "Dhaka"
    past, future = live_forecast(name)
    print(f"{name}: last reading {past['pm2_5'].iloc[-1]:.1f} at {past['time'].iloc[-1]}")
    print(future.iloc[[0, 5, 11, 23, 47, 71]].round(1).to_string(index=False))
