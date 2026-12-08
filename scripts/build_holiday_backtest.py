"""Build an expanding-window, out-of-sample holiday diagnostic artifact.

This diagnostic fits temporary models only; it does not alter production
forecasts, model files, splits, or tuning results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forecasting import (  # noqa: E402
    FEATURES,
    calendar_lookup,
    create_daily_features,
    load_hourly_data,
)
from run_pipeline import train_model  # noqa: E402


def build_holiday_backtest() -> pd.DataFrame:
    outputs = ROOT / "outputs"
    processed = ROOT / "data" / "processed"
    metadata = json.loads(
        (outputs / "pipeline_metadata.json").read_text(encoding="utf-8")
    )
    feature_columns = list(metadata["selected_feature_columns"])
    settings = dict(metadata["selected_settings"])
    if feature_columns != FEATURES:
        raise ValueError("Holiday backtest feature set differs from production.")

    raw = load_hourly_data(ROOT)
    calendar = calendar_lookup(raw)
    examples = pd.concat(
        [
            pd.read_csv(processed / "train_features.csv", parse_dates=["datetime"]),
            pd.read_csv(
                processed / "validation_features.csv",
                parse_dates=["datetime"],
            ),
        ],
        ignore_index=True,
    )
    daily = raw.assign(date=raw["datetime"].dt.normalize()).groupby("date").agg(
        holiday=("holiday", "first"),
        observed_hours=("cnt", "count"),
    )
    test_start = pd.Timestamp(metadata["test_start"]).normalize()
    holiday_dates = daily.loc[
        (daily.index.year == 2012)
        & (daily.index < test_start)
        & (daily["holiday"] == 1)
        & (daily["observed_hours"] == 24)
    ].index

    rows: list[dict[str, object]] = []
    for target in holiday_dates:
        fitting = examples.loc[
            (examples["datetime"].dt.normalize() < target)
        ].dropna(subset=["cnt"])
        if fitting.empty:
            continue
        model = train_model(fitting, settings, feature_columns)
        history = raw.loc[raw["datetime"] < target]
        features = create_daily_features(history, target, calendar)
        predictions = np.clip(
            model.predict(features[feature_columns]),
            0,
            None,
        )
        actual = (
            raw.loc[raw["datetime"].dt.normalize() == target]
            .set_index("datetime")["cnt"]
            .reindex(features["datetime"])
            .to_numpy(dtype=float)
        )
        if len(actual) != 24 or not np.isfinite(actual).all():
            continue

        actual_total = float(actual.sum())
        predicted_total = float(predictions.sum())
        daily_error = predicted_total - actual_total
        predicted_peak_index = int(np.argmax(predictions))
        actual_at_predicted_peak = float(actual[predicted_peak_index])
        peak_error = float(predictions[predicted_peak_index]) - actual_at_predicted_peak
        rows.append(
            {
                "date": target.strftime("%Y-%m-%d"),
                "training_rows": int(len(fitting)),
                "observed_hours": 24,
                "actual_total": actual_total,
                "predicted_total": predicted_total,
                "daily_absolute_error_percent": (
                    abs(daily_error) / actual_total * 100
                    if actual_total > 0
                    else np.nan
                ),
                "daily_signed_error_percent": (
                    daily_error / actual_total * 100
                    if actual_total > 0
                    else np.nan
                ),
                "predicted_peak_hour": predicted_peak_index,
                "predicted_peak_rentals": float(
                    predictions[predicted_peak_index]
                ),
                "actual_at_predicted_peak": actual_at_predicted_peak,
                "peak_signed_error_percent": (
                    peak_error / actual_at_predicted_peak * 100
                    if actual_at_predicted_peak > 0
                    else np.nan
                ),
                "actual_peak_hour": int(np.argmax(actual)),
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No complete earlier-2012 public holidays were available.")
    outputs.mkdir(parents=True, exist_ok=True)
    result.to_csv(outputs / "holiday_backtest.csv", index=False)
    return result


if __name__ == "__main__":
    backtest = build_holiday_backtest()
    print(backtest.to_string(index=False))
