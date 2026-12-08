"""Operator-facing explanations grounded in model outputs and SHAP values."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

import numpy as np
import pandas as pd

from forecasting import FEATURES, WEATHER_FEATURES


DRIVER_GROUPS: dict[str, tuple[str, ...]] = {
    "Time of day": (
        "hour",
        "hour_sin",
        "hour_cos",
        "is_rush_hour",
    ),
    "Day type": (
        "weekday",
        "weekday_sin",
        "weekday_cos",
        "weekend",
        "holiday",
        "workingday",
        "season",
    ),
    "Same time last week": (
        "lag_168",
        "lag_336",
        "lag_504",
        "same_weekday_hour_mean_4w",
        "same_weekday_hour_mean_8w",
        "same_weekday_last_week_total",
    ),
    "Recent demand": (
        "lag_24",
        "lag_48",
        "lag_72",
        "mean_24h",
        "mean_7d",
        "median_7d",
        "trend_24h_vs_7d",
        "same_hour_mean_4w",
        "same_hour_mean_8w",
        "same_hour_median_8w",
        "previous_day_total",
        "previous_week_total",
        "hour_share_previous_day",
        "hour_share_four_week_profile",
        "recent_level_change",
        "week_level_change",
    ),
    "Time of year": (
        "month",
        "day",
        "year",
        "day_of_year",
    ),
    "Recent weather": tuple(WEATHER_FEATURES),
}

MIN_CITED_EFFECT = 15.0


def driver_groups_for(features: Sequence[str] = FEATURES) -> dict[str, tuple[str, ...]]:
    """Return only operator groups represented by the fitted model features."""

    feature_set = set(features)
    grouped = [feature for members in DRIVER_GROUPS.values() for feature in members]
    duplicates = sorted({feature for feature in grouped if grouped.count(feature) > 1})
    unknown = sorted(feature_set - set(grouped))
    if duplicates or unknown:
        raise ValueError(
            f"Driver groups must cover model features exactly once; "
            f"duplicates={duplicates}, unknown={unknown}"
        )
    active_groups: dict[str, tuple[str, ...]] = {}
    for group, members in DRIVER_GROUPS.items():
        active_members = tuple(
            feature for feature in members if feature in feature_set
        )
        if active_members:
            active_groups[group] = active_members
    return active_groups


def validate_driver_groups(features: Sequence[str] = FEATURES) -> None:
    grouped = driver_groups_for(features)
    covered = {feature for members in grouped.values() for feature in members}
    if covered != set(features):
        raise ValueError(
            f"Driver groups do not cover the model features: "
            f"missing={sorted(set(features) - covered)}"
        )


def select_reference_dates(
    history: pd.DataFrame,
    target_date: str | date | pd.Timestamp,
    *,
    count: int = 8,
) -> list[pd.Timestamp]:
    """Select the latest complete, non-holiday days of the target weekday."""

    required = {"datetime", "holiday", "prediction"}
    missing = required - set(history.columns)
    if missing:
        raise ValueError(f"Reference history is missing columns: {sorted(missing)}")
    if count < 1:
        raise ValueError("Reference day count must be positive.")

    target = pd.Timestamp(target_date).normalize()
    frame = history.loc[:, ["datetime", "holiday", "prediction"]].copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["date"] = frame["datetime"].dt.normalize()
    frame = frame.loc[
        (frame["date"] < target)
        & (frame["datetime"].dt.day_of_week == target.day_of_week)
        & (frame["holiday"] == 0)
        & np.isfinite(frame["prediction"])
    ]
    complete_dates = (
        frame.groupby("date")
        .agg(rows=("prediction", "size"), hours=("datetime", "nunique"))
        .loc[lambda values: (values["rows"] == 24) & (values["hours"] == 24)]
        .index
        .sort_values()
    )
    selected = list(complete_dates[-count:])
    if len(selected) != count:
        raise ValueError(
            f"Only {len(selected)} complete prior non-holiday comparison days "
            f"are available; {count} are required."
        )
    return selected


def grouped_shap_deltas(
    selected_shap: Mapping[str, float],
    reference_shap: Sequence[Mapping[str, float]],
    selected_prediction: float,
    reference_predictions: Sequence[float],
    feature_names: Sequence[str] = FEATURES,
) -> dict[str, float]:
    """Compute grouped SHAP differences from the mean comparable-day output."""

    groups = driver_groups_for(feature_names)
    validate_driver_groups(feature_names)
    if len(reference_shap) != len(reference_predictions) or not reference_shap:
        raise ValueError("Reference SHAP rows and predictions must have equal non-zero length.")
    if set(selected_shap) != set(feature_names):
        raise ValueError("Selected SHAP values must cover the model's full feature set.")
    if any(set(row) != set(feature_names) for row in reference_shap):
        raise ValueError("Every reference SHAP row must cover the model's full feature set.")

    reference_mean = {
        feature: float(np.mean([row[feature] for row in reference_shap]))
        for feature in feature_names
    }
    effects = {
        group: float(
            sum(float(selected_shap[feature]) - reference_mean[feature] for feature in members)
        )
        for group, members in groups.items()
    }
    delta = float(selected_prediction - np.mean(reference_predictions))
    if not np.isclose(sum(effects.values()), delta, rtol=0, atol=1e-5):
        raise AssertionError(
            f"Grouped SHAP effects sum to {sum(effects.values()):.10f}, "
            f"not the forecast-reference difference {delta:.10f}."
        )
    return effects


def display_effects(effects: Mapping[str, float]) -> dict[str, float]:
    """Round each attribution independently without reallocating rounding error."""

    return {group: round(float(value), 1) for group, value in effects.items()}


def cited_driver_effects(
    effects: Mapping[str, float],
    *,
    minimum_effect: float = MIN_CITED_EFFECT,
    positive_limit: int = 3,
    negative_limit: int = 2,
) -> dict[str, float]:
    """Keep only material effects, ordered by direction and absolute size."""

    positive = sorted(
        (
            (group, float(value))
            for group, value in effects.items()
            if value >= minimum_effect
        ),
        key=lambda item: item[1],
        reverse=True,
    )[:positive_limit]
    negative = sorted(
        (
            (group, float(value))
            for group, value in effects.items()
            if value <= -minimum_effect
        ),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:negative_limit]
    return dict([*positive, *negative])


def _reason_phrase(
    group: str,
    effect: float,
    target_date: str | date | pd.Timestamp,
    reference_dates: Sequence[pd.Timestamp] | None,
) -> str:
    direction = "higher" if effect > 0 else "quieter"
    if group == "Time of year" and reference_dates is not None and len(reference_dates) > 0:
        target_month = pd.Timestamp(target_date).strftime("%B")
        reference_months = sorted(
            {pd.Timestamp(value).strftime("%B") for value in reference_dates},
            key=lambda month: pd.Timestamp(f"2000 {month} 1").month,
        )
        reference_period = (
            reference_months[0]
            if len(reference_months) == 1
            else " and ".join(reference_months)
        )
        return (
            f"the seasonal demand pattern for {target_month} is {direction} "
            f"than the {reference_period} comparison days"
        )

    descriptions = {
        "Time of day": "the usual demand pattern for this hour",
        "Day type": "the weekday and holiday pattern for this date",
        "Same time last week": "rental activity around this time last week",
        "Recent demand": "rental activity in the recent days",
        "Recent weather": "weather observed before the forecast date",
    }
    return f"{descriptions.get(group, 'the comparable-day pattern')} is {direction}"


def _reason_sentences(
    effects: Mapping[str, float],
    target_date: str | date | pd.Timestamp,
    reference_dates: Sequence[pd.Timestamp] | None,
) -> list[str]:
    shown_effects = display_effects(cited_driver_effects(effects))
    return [
        f"about {abs(value):,.1f} {'more' if value > 0 else 'fewer'} rentals because "
        f"{_reason_phrase(group, value, target_date, reference_dates)}"
        for group, value in shown_effects.items()
    ]


def day_level_paragraph(
    model_name: str,
    target_date: str | date | pd.Timestamp,
    forecast_total: float,
    reference_total: float,
    reference_dates: Sequence[pd.Timestamp],
    effects: Mapping[str, float] | None = None,
) -> str:
    target = pd.Timestamp(target_date)
    weekday = target.strftime("%A")
    difference = forecast_total - reference_total
    direction = "above" if difference >= 0 else "below"
    start_date = pd.Timestamp(min(reference_dates))
    end_date = pd.Timestamp(max(reference_dates))
    date_range = (
        f"{start_date.strftime('%b')} {start_date.day} - "
        f"{end_date.strftime('%b')} {end_date.day}"
    )
    paragraph = (
        f"{model_name} forecasts {forecast_total:,.0f} rentals for "
        f"{target.strftime('%A, %B')} {target.day}, "
        f"{abs(difference):,.0f} {direction} its typical {weekday}: {reference_total:,.0f} "
        f"rentals, the model's average output over the eight previous non-holiday "
        f"{weekday}s ({date_range})."
    )
    if model_name == "CatBoost" and effects:
        reasons = _reason_sentences(effects, target, reference_dates)
        if reasons:
            paragraph += " Main drivers: " + "; ".join(reasons) + "."
    return paragraph


def grouped_peak_paragraph(
    hour_label: str,
    selected_prediction: float,
    reference_prediction: float,
    effects: Mapping[str, float],
    *,
    target_date: str | date | pd.Timestamp | None = None,
    reference_dates: Sequence[pd.Timestamp] | None = None,
) -> str:
    delta = round(selected_prediction - reference_prediction, 1)
    reasons = _reason_sentences(
        effects,
        target_date or pd.Timestamp.today().normalize(),
        reference_dates,
    )
    direction = "above" if delta >= 0 else "below"
    reason_text = (
        "; ".join(reasons)
        if reasons
        else "no single driver differed by 15 rentals or more"
    )
    return (
        f"At {hour_label}, the model predicts {selected_prediction:,.0f} rentals, "
        f"{abs(delta):,.1f} {direction} the comparable-hour reference of "
        f"{reference_prediction:,.1f}. Main drivers: {reason_text}."
    )


def direct_model_peak_paragraph(
    model_name: str,
    hour_label: str,
    prediction: float,
    reference: float,
) -> str:
    difference = prediction - reference
    direction = "above" if difference >= 0 else "below"
    if model_name == "Seasonal Profile":
        mechanism = (
            "It averages the previous four same-hour observations and has no explicit "
            "holiday or weather adjustment."
        )
    elif model_name == "SARIMAX":
        mechanism = (
            "It fits daily and weekly Fourier cycles plus known holiday, working-day, "
            "and season indicators. It does not use recent rental counts, weather, or "
            "autoregressive residual terms."
        )
    else:
        raise ValueError(f"No direct mechanism description is defined for {model_name!r}.")
    return (
        f"At {hour_label}, {model_name} predicts {prediction:,.0f} rentals, "
        f"{abs(difference):,.1f} {direction} its comparable-hour reference of "
        f"{reference:,.1f}. {mechanism}"
    )


def hour_label(hour: int) -> str:
    timestamp = pd.Timestamp("2000-01-01") + pd.Timedelta(hours=hour)
    return timestamp.strftime("%I %p").lstrip("0")
