"""Comparable forecast metrics for matching observed windows."""

from __future__ import annotations

import numpy as np
import pandas as pd


def forecast_metrics(
    frame: pd.DataFrame,
    prediction_column: str = "prediction",
) -> dict[str, float | int]:
    valid = frame.dropna(subset=["cnt", prediction_column])
    if valid.empty:
        raise ValueError("There are no observed target rows to evaluate.")
    actual = valid["cnt"].astype(float)
    error = valid[prediction_column].astype(float) - actual
    denominator = float(actual.abs().sum())
    if denominator <= 0:
        raise ValueError("WAPE is undefined because observed demand sums to zero.")
    return {
        "MAE": float(error.abs().mean()),
        "RMSE": float(np.sqrt(error.pow(2).mean())),
        "WAPE": float(error.abs().sum() / denominator * 100),
        "rows": int(len(valid)),
    }


def paired_forecast_metrics(
    selected: pd.DataFrame,
    baseline: pd.DataFrame,
) -> dict[str, dict[str, float | int] | float]:
    required = {"datetime", "cnt", "prediction"}
    for label, frame in (("selected", selected), ("baseline", baseline)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{label.title()} forecast is missing columns: {sorted(missing)}")

    left = selected[["datetime", "cnt", "prediction"]].rename(
        columns={"cnt": "selected_actual", "prediction": "selected_prediction"}
    )
    right = baseline[["datetime", "cnt", "prediction"]].rename(
        columns={"cnt": "baseline_actual", "prediction": "baseline_prediction"}
    )
    paired = left.merge(right, on="datetime", how="inner", validate="one_to_one")
    known_actual = paired.dropna(subset=["selected_actual", "baseline_actual"])
    if not np.allclose(
        known_actual["selected_actual"],
        known_actual["baseline_actual"],
        rtol=0,
        atol=0,
    ):
        raise ValueError("Selected and baseline forecasts disagree on actual values.")
    paired["cnt"] = paired["selected_actual"]
    paired = paired.drop(columns=["selected_actual", "baseline_actual"])
    common = paired.dropna(
        subset=["cnt", "selected_prediction", "baseline_prediction"]
    )
    if common.empty:
        raise ValueError("Selected and baseline forecasts have no common observed rows.")
    selected_metrics = forecast_metrics(
        common.rename(columns={"selected_prediction": "prediction"})
    )
    baseline_metrics = forecast_metrics(
        common.rename(columns={"baseline_prediction": "prediction"})
    )
    improvement = (
        (baseline_metrics["MAE"] - selected_metrics["MAE"])
        / baseline_metrics["MAE"]
        * 100
        if baseline_metrics["MAE"] > 0
        else 0.0
    )
    return {
        "selected": selected_metrics,
        "baseline": baseline_metrics,
        "improvement_percent": float(improvement),
    }
