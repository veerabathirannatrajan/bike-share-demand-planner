"""Operator actions derived from a daily forecast and its comparison reference."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from explanations import hour_label, round_rentals_to_ten


@dataclass(frozen=True)
class RebalancingWindow:
    start_hour: int
    end_hour: int
    starts_previous_day: bool
    ends_next_day: bool
    peak_hours: tuple[int, ...]
    expected_rentals: float


def rebalancing_windows(day: pd.DataFrame) -> list[RebalancingWindow]:
    required = {"datetime", "prediction"}
    missing = required - set(day.columns)
    if missing:
        raise ValueError(f"Forecast day is missing columns: {sorted(missing)}")
    peaks = day.nlargest(3, "prediction").sort_values("datetime")
    groups: list[list[pd.Series]] = []
    for _, peak in peaks.iterrows():
        hour = int(pd.Timestamp(peak["datetime"]).hour)
        if groups and hour == int(pd.Timestamp(groups[-1][-1]["datetime"]).hour) + 1:
            groups[-1].append(peak)
        else:
            groups.append([peak])

    windows: list[RebalancingWindow] = []
    for group in groups:
        first_hour = int(pd.Timestamp(group[0]["datetime"]).hour)
        last_hour = int(pd.Timestamp(group[-1]["datetime"]).hour)
        windows.append(
            RebalancingWindow(
                start_hour=(first_hour - 1) % 24,
                end_hour=(last_hour + 1) % 24,
                starts_previous_day=first_hour == 0,
                ends_next_day=last_hour == 23,
                peak_hours=tuple(
                    int(pd.Timestamp(peak["datetime"]).hour) for peak in group
                ),
                expected_rentals=float(
                    sum(float(peak["prediction"]) for peak in group)
                ),
            )
        )
    return windows


def forecast_recommendation(
    day: pd.DataFrame,
    reference_total: float,
    reliability: str,
    *,
    holiday: bool = False,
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
    schedule: list[str] = []
    for window in rebalancing_windows(day):
        start = hour_label(window.start_hour)
        end = hour_label(window.end_hour)
        start_day = " the previous day" if window.starts_previous_day else ""
        end_day = " the following day" if window.ends_next_day else ""
        peak_labels = " and ".join(hour_label(hour) for hour in window.peak_hours)
        expected = round_rentals_to_ten(window.expected_rentals)
        schedule.append(
            f"at {start}{start_day} for the {peak_labels} peak window "
            f"(about {expected:,} rentals expected across those peaks; finish by "
            f"{end}{end_day})"
        )

    message = "Start rebalancing " + "; then ".join(schedule) + "."
    if holiday:
        holiday_schedule = []
        for window in rebalancing_windows(day):
            start = pd.Timestamp("2000-01-01") + pd.Timedelta(
                hours=window.start_hour,
                minutes=30,
            )
            peak_labels = " and ".join(hour_label(hour) for hour in window.peak_hours)
            expected = round_rentals_to_ten(window.expected_rentals)
            holiday_schedule.append(
                f"at {start.strftime('%I:%M %p').lstrip('0')} for the {peak_labels} "
                f"peak window (about {expected:,} rentals expected across those peaks)"
            )
        return (
            "Holiday plan: use smaller top-ups, starting 30 minutes before each "
            "forecast peak rather than an early commuter-size deployment. "
            "Start rebalancing "
            + "; then ".join(holiday_schedule)
            + ". Keep an extra fleet buffer and re-check at 7 AM."
        )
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
