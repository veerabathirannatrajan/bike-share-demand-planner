"""Operator actions derived from a daily forecast and its comparison reference."""

from __future__ import annotations

import pandas as pd

from explanations import hour_label


def forecast_recommendation(
    day: pd.DataFrame,
    reference_total: float,
    reliability: str,
) -> str:
    required = {"datetime", "prediction"}
    missing = required - set(day.columns)
    if missing:
        raise ValueError(f"Forecast day is missing columns: {sorted(missing)}")
    if reference_total <= 0:
        raise ValueError("The typical comparable-day total must be positive.")
    if reliability not in {"High", "Medium", "Low"}:
        raise ValueError(f"Unknown reliability level: {reliability}")

    forecast_total = float(day["prediction"].sum())
    difference_percent = (forecast_total - reference_total) / reference_total * 100
    peaks = day.nlargest(3, "prediction").sort_values("datetime")
    schedule: list[str] = []
    for _, peak in peaks.iterrows():
        peak_hour = int(pd.Timestamp(peak["datetime"]).hour)
        start_hour = (peak_hour - 1) % 24
        when = " the previous day" if peak_hour == 0 else ""
        schedule.append(
            f"{hour_label(start_hour)}{when} before the {hour_label(peak_hour)} peak"
        )

    message = "Start rebalancing " + "; ".join(schedule) + "."
    if difference_percent > 15 or reliability == "Low":
        reasons = []
        if difference_percent > 15:
            reasons.append(f"forecast demand is {difference_percent:.1f}% above typical")
        if reliability == "Low":
            reasons.append("reliability is Low")
        message += " Add an extra fleet buffer because " + " and ".join(reasons) + "."
    if reliability != "High" or abs(difference_percent) > 15:
        message += " Re-check the plan at 7 AM because this is an unusual day."
    return message
