"""Train the PM2.5 forecast models and measure them honestly.

Usage:
    python -m src.train

Steps:
  1. Build rows for every city.
  2. Split by time: the newest TEST_DAYS are never seen during training.
  3. Train LightGBM for each horizon group (middle forecast + a low and a high
     line for an 80% range).
  4. Compare with two simple baselines on the test period.
  5. Refit on all data and save the models for the dashboard.
"""
from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import (CITIES, DATA_DIR, HORIZON_GROUPS, MAX_HORIZON, MODEL_DIR,
                     ORIGIN_STEP_HOURS, TEST_DAYS)
from .features import FEATURES, make_rows, regular_hourly

VALID_DAYS = 60
QUANTILES = {"low": 0.1, "high": 0.9}
OBJECTIVES = {"main": ("regression_l1", None), "low": ("quantile", 0.1),
              "high": ("quantile", 0.9)}
PARAMS = dict(
    n_estimators=800,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)


def build_dataset(history: pd.DataFrame, step: int, first: int = 1,
                  last: int = MAX_HORIZON) -> pd.DataFrame:
    parts = []
    for city in CITIES:
        frame = regular_hourly(history[history["city"] == city].drop(columns="city"))
        origins = np.arange(0, len(frame), step)
        parts.append(make_rows(frame, city, origins, max_horizon=last, min_horizon=first))
    rows = pd.concat(parts, ignore_index=True)
    # A row is usable only if we know the current value and the true answer.
    rows = rows.dropna(subset=["y", "pm_now"]).reset_index(drop=True)
    # The model learns the change from now, which is easier than the raw level.
    rows["delta"] = rows["y"] - rows["pm_now"]
    return rows


def fit(train: pd.DataFrame, valid: pd.DataFrame | None, kind: str,
        n_estimators: int | None = None) -> lgb.LGBMRegressor:
    objective, alpha = OBJECTIVES[kind]
    params = dict(PARAMS, objective=objective)
    if alpha is not None:
        params["alpha"] = alpha
    if n_estimators is not None:
        params["n_estimators"] = n_estimators
    model = lgb.LGBMRegressor(**params)
    if valid is None:
        model.fit(train[FEATURES], train["delta"], categorical_feature=["city_code"])
    else:
        model.fit(
            train[FEATURES], train["delta"],
            eval_set=[(valid[FEATURES], valid["delta"])],
            categorical_feature=["city_code"],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
    return model


def predict_groups(groups: list[dict], rows: pd.DataFrame, kind: str) -> np.ndarray:
    """Predict PM2.5 for every row, sending each row to the model for its horizon."""
    out = np.full(len(rows), np.nan)
    horizon = rows["horizon"].to_numpy()
    for group in groups:
        mask = (horizon >= group["first"]) & (horizon <= group["last"])
        if mask.any():
            part = rows.loc[mask]
            out[mask] = part["pm_now"].to_numpy() + group[kind].predict(part[FEATURES])
    return np.clip(out, 0, None)


def score(y: np.ndarray, pred: np.ndarray) -> dict:
    error = pred - y
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    history = pd.read_parquet(DATA_DIR / "history.parquet")

    end = history["time"].max()
    test_start = end - pd.Timedelta(days=TEST_DAYS)
    valid_start = test_start - pd.Timedelta(days=VALID_DAYS)
    print(f"Test period: {test_start:%Y-%m-%d} -> {end:%Y-%m-%d}")

    groups, all_rows, valid_parts, train_rows = [], [], [], 0
    for first, last, step in HORIZON_GROUPS:
        rows = build_dataset(history, step, first, last)
        # No training row may have its answer inside a later period.
        train = rows[rows["target_time"] < valid_start]
        valid = rows[(rows["origin_time"] >= valid_start) & (rows["target_time"] < test_start)]
        print(f"Hours {first}-{last}: train {len(train):,} | valid {len(valid):,}")
        group = {"first": first, "last": last}
        for kind in OBJECTIVES:
            group[kind] = fit(train, valid, kind)
        groups.append(group)
        all_rows.append(rows)
        valid_parts.append(valid)
        train_rows += len(train)

    # The raw range is too narrow, so widen it using the validation period:
    # for each horizon, find how far the truth usually falls outside the range.
    valid = pd.concat(valid_parts, ignore_index=True)
    valid["miss"] = np.maximum(predict_groups(groups, valid, "low") - valid["y"],
                               valid["y"] - predict_groups(groups, valid, "high"))
    widen = valid.groupby("horizon")["miss"].quantile(0.8).clip(lower=0)
    widen = widen.rolling(5, center=True, min_periods=1).mean()

    # Every horizon is tested from the same start points.
    test = build_dataset(history, ORIGIN_STEP_HOURS)
    test = test[test["origin_time"] >= test_start].copy()
    test["pred"] = predict_groups(groups, test, "main")
    extra = test["horizon"].map(widen).to_numpy()
    test["pred_low"] = np.clip(predict_groups(groups, test, "low") - extra, 0, None)
    test["pred_high"] = predict_groups(groups, test, "high") + extra
    test["pred_low"] = np.minimum(test["pred_low"], test["pred"])
    test["pred_high"] = np.maximum(test["pred_high"], test["pred"])

    y = test["y"].to_numpy()
    methods = {"model": "pred", "persistence": "baseline_persistence",
               "same_hour_last_day": "baseline_same_hour"}

    def table(part: pd.DataFrame) -> dict:
        return {name: score(part["y"].to_numpy(), part[col].to_numpy())
                for name, col in methods.items()}

    metrics = {
        "test_start": f"{test_start:%Y-%m-%d}",
        "test_end": f"{end:%Y-%m-%d}",
        "train_rows": int(train_rows),
        "test_rows": int(len(test)),
        "overall": table(test),
        "coverage_80": float(((y >= test["pred_low"]) & (y <= test["pred_high"])).mean()),
    }
    buckets = {"1-3 h": (1, 3), "4-12 h": (4, 12), "13-24 h": (13, 24),
               "25-48 h": (25, 48), "49-72 h": (49, 72)}
    metrics["by_horizon"] = {label: table(test[test["horizon"].between(low, high)])
                             for label, (low, high) in buckets.items()}
    metrics["by_city"] = {city: table(part) for city, part in test.groupby("city")}

    print("\nTest MAE (ug/m3), lower is better")
    print(f"{'':10s}{'model':>10s}{'persist.':>10s}{'same hour':>10s}")
    for label, values in {"all": metrics["overall"], **metrics["by_horizon"],
                          **metrics["by_city"]}.items():
        print(f"{label:10s}{values['model']['mae']:10.2f}{values['persistence']['mae']:10.2f}"
              f"{values['same_hour_last_day']['mae']:10.2f}")
    print(f"80% range actually contains the truth {metrics['coverage_80']:.1%} of the time")

    long_model = groups[-1]["main"]
    importance = pd.Series(long_model.booster_.feature_importance("gain"), index=FEATURES)
    importance = (importance / importance.sum()).sort_values(ascending=False)
    metrics["feature_importance"] = {k: float(v) for k, v in importance.items()}
    print("\nTop features:", ", ".join(importance.index[:8]))

    keep = ["city", "origin_time", "target_time", "horizon", "y", "pred", "pred_low",
            "pred_high", "baseline_persistence", "baseline_same_hour",
            "target_rain", "target_wind_speed"]
    test[keep].to_parquet(DATA_DIR / "test_predictions.parquet", index=False)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Final models use every row, with the tree counts found above.
    print("\nRefitting on all data...")
    final = []
    for group, rows in zip(groups, all_rows):
        item = {"first": group["first"], "last": group["last"]}
        for kind in OBJECTIVES:
            trees = max(group[kind].best_iteration_ or 0, 50)
            item[kind] = fit(rows, None, kind, n_estimators=trees)
        final.append(item)
    joblib.dump({"groups": final, "features": FEATURES,
                 "widen": {int(k): float(v) for k, v in widen.items()},
                 "trained_until": f"{end:%Y-%m-%d}"}, MODEL_DIR / "model.joblib", compress=3)
    print(f"Saved models to {MODEL_DIR}")


if __name__ == "__main__":
    main()
