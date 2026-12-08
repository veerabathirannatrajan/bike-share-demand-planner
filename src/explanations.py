"""Operator-facing explanations grounded in model outputs."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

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
    ),
    "Same hour in previous weeks": (
        "lag_168",
        "lag_336",
        "lag_504",
        "same_hour_mean_4w",
        "same_hour_mean_8w",
        "same_hour_median_8w",
        "same_weekday_hour_mean_4w",
        "same_weekday_hour_mean_8w",
        "same_weekday_last_week_total",
    ),
    "Same hour yesterday and the day before": (
        "lag_24",
        "lag_48",
        "hour_share_previous_day",
    ),
    "Overall recent demand level and trend": (
        "lag_72",
        "mean_24h",
        "mean_7d",
        "median_7d",
        "trend_24h_vs_7d",
        "previous_day_total",
        "previous_week_total",
        "hour_share_four_week_profile",
        "recent_level_change",
        "week_level_change",
    ),
    "Time of year": (
        "season",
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
    excluded_dates: Collection[str | date | pd.Timestamp] = (),
) -> list[pd.Timestamp]:
    """Select complete, non-holiday, non-abnormal days of the target weekday."""

    required = {"datetime", "holiday", "prediction"}
    missing = required - set(history.columns)
    if missing:
        raise ValueError(f"Reference history is missing columns: {sorted(missing)}")
    if count < 1:
        raise ValueError("Reference day count must be positive.")

    target = pd.Timestamp(target_date).normalize()
    excluded = {pd.Timestamp(value).normalize() for value in excluded_dates}
    frame = history.loc[:, ["datetime", "holiday", "prediction"]].copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["date"] = frame["datetime"].dt.normalize()
    frame = frame.loc[
        (frame["date"] < target)
        & (frame["datetime"].dt.day_of_week == target.day_of_week)
        & (frame["holiday"] == 0)
        & ~frame["date"].isin(excluded)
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


def format_rental_effect(effect: float) -> str:
    """Render a signed effect as plain-language more/fewer rentals."""

    rounded = Decimal(str(float(effect))).quantize(
        Decimal("0.1"),
        rounding=ROUND_HALF_UP,
    )
    if rounded == 0:
        return "0.0 rentals"
    direction = "more" if rounded > 0 else "fewer"
    return f"{abs(rounded):,.1f} {direction} rentals"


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
    direction = "usually busier" if effect > 0 else "usually quieter"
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
            f"{target_month} is {direction} than {reference_period}"
        )

    descriptions = {
        "Time of day": "this hour is usually busier" if effect > 0 else "this hour is usually quieter",
        "Day type": "this weekday and calendar pattern usually brings more rentals" if effect > 0 else "this weekday and calendar pattern usually brings fewer rentals",
        "Same hour in previous weeks": "this hour has been busier in previous weeks" if effect > 0 else "this hour has been quieter in previous weeks",
        "Same hour yesterday and the day before": "this hour was busier yesterday and on the day before" if effect > 0 else "this hour was quieter yesterday and on the day before",
        "Overall recent demand level and trend": "overall demand levels and trend pointed higher" if effect > 0 else "overall demand levels and trend pointed lower",
    }
    return descriptions.get(
        group,
        "the comparable-day pattern usually brings more rentals"
        if effect > 0
        else "the comparable-day pattern usually brings fewer rentals",
    )


def _reason_sentences(
    effects: Mapping[str, float],
    target_date: str | date | pd.Timestamp,
    reference_dates: Sequence[pd.Timestamp] | None,
) -> list[str]:
    shown_effects = cited_driver_effects(effects)
    return [
        f"about {abs(round_rentals_to_ten(value)):,} "
        f"{'more' if value > 0 else 'fewer'} rentals because "
        f"{_reason_phrase(group, value, target_date, reference_dates)}"
        for group, value in shown_effects.items()
    ]


def _reason_bullets(
    effects: Mapping[str, float],
    target_date: str | date | pd.Timestamp,
    reference_dates: Sequence[pd.Timestamp] | None,
    net_difference: float,
) -> list[str]:
    cited_effects = cited_driver_effects(effects)
    lines = [
        f"- **About {abs(round_rentals_to_ten(value)):,} "
        f"{'more' if value > 0 else 'fewer'} rentals** because "
        f"{_reason_phrase(group, value, target_date, reference_dates)}."
        for group, value in cited_effects.items()
    ]
    if effects:
        # Keep the displayed list additive after rounding without assigning a
        # remainder to any individual model-driver group.
        rounded_other_effect = round_rentals_to_ten(net_difference) - sum(
            round_rentals_to_ten(value) for value in cited_effects.values()
        )
        if rounded_other_effect:
            lines.append(
                f"- **Other small factors:** about "
                f"{abs(rounded_other_effect):,} "
                f"{'more' if rounded_other_effect > 0 else 'fewer'} rentals combined."
            )
        else:
            lines.append(
                "- **Other small factors:** no net difference when combined."
            )
    else:
        lines.append("- No single reason was large enough to call out.")
    return lines


def round_rentals_to_ten(value: float) -> int:
    tens = (Decimal(str(value)) / Decimal(10)).quantize(
        Decimal("1"),
        rounding=ROUND_HALF_UP,
    )
    return int(tens * 10)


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
    displayed_forecast = round_rentals_to_ten(forecast_total)
    displayed_reference = round_rentals_to_ten(reference_total)
    difference = displayed_forecast - displayed_reference
    direction = "more" if difference >= 0 else "fewer"
    start_date = pd.Timestamp(min(reference_dates))
    end_date = pd.Timestamp(max(reference_dates))
    date_range = (
        f"{start_date.strftime('%b')} {start_date.day} - "
        f"{end_date.strftime('%b')} {end_date.day}"
    )
    paragraph = (
        f"About {displayed_forecast:,} rentals are expected on "
        f"{target.strftime('%A, %B')} {target.day}, compared with about "
        f"{displayed_reference:,} on a typical {weekday}. That reference "
        f"is the model's average output across the eight previous eligible "
        f"{weekday}s ({date_range})."
    )
    if model_name == "CatBoost" and effects:
        reasons = _reason_sentences(effects, target, reference_dates)
        if reasons:
            paragraph += " Main changes: " + "; ".join(reasons) + "."
        uncited = cited_driver_effects(effects)
        other_effect = round_rentals_to_ten(difference) - sum(
            round_rentals_to_ten(value) for value in uncited.values()
        )
        if other_effect:
            paragraph += (
                f" Other small factors: about {abs(other_effect):,} "
                f"{'more' if other_effect > 0 else 'fewer'} rentals combined."
            )
        else:
            paragraph += " Other small factors: no net difference when combined."
    elif model_name == "Seasonal Profile":
        paragraph += (
            " It averages the previous four same-hour observations and does not "
            "adjust for holidays, weather, or trends."
        )
    elif model_name == "SARIMAX":
        paragraph += (
            " It follows daily and weekly patterns plus known calendar effects; "
            "it does not use recent rentals or weather."
        )
    paragraph += (
        f" Overall, about {abs(round_rentals_to_ten(difference)):,} {direction} rentals "
        "than typical."
    )
    return paragraph


def grouped_peak_paragraph(
    hour_label: str,
    selected_prediction: float,
    reference_prediction: float,
    effects: Mapping[str, float],
    *,
    target_date: str | date | pd.Timestamp | None = None,
    reference_dates: Sequence[pd.Timestamp] | None = None,
    within_day_effects: Mapping[str, float] | None = None,
    day_average_prediction: float | None = None,
) -> str:
    displayed_prediction = round_rentals_to_ten(selected_prediction)
    displayed_reference = round_rentals_to_ten(reference_prediction)
    delta = displayed_prediction - displayed_reference
    target = pd.Timestamp(target_date or pd.Timestamp.today().normalize())
    reasons = _reason_bullets(
        effects,
        target,
        reference_dates,
        delta,
    )
    day_reasons = _reason_bullets(
        within_day_effects or {},
        target,
        reference_dates,
        displayed_prediction
        - (
            round_rentals_to_ten(day_average_prediction)
            if day_average_prediction is not None
            else 0
        ),
    )
    typical_difference = delta
    typical_direction = "more" if typical_difference >= 0 else "fewer"
    day_difference = displayed_prediction - (
        round_rentals_to_ten(day_average_prediction)
        if day_average_prediction is not None
        else 0
    )
    day_average = (
        round_rentals_to_ten(day_average_prediction)
        if day_average_prediction is not None
        else 0
    )
    net_difference = round_rentals_to_ten(delta)
    net_direction = "more" if net_difference >= 0 else "fewer"
    return "\n".join(
        [
            f"**Why this hour is busy**",
            "",
            f"At {hour_label}, the forecast is about "
            f"{displayed_prediction:,} rentals, compared with "
            f"the day's average of about {day_average:,}; that is about "
            f"{abs(day_difference):,} "
            f"{'higher' if day_difference >= 0 else 'lower'}.",
            *day_reasons,
            "",
            f"**Compared with a typical {target.strftime('%A')} at this hour**",
            "",
            f"About "
            f"{displayed_prediction:,} rentals are expected, "
            f"{abs(typical_difference):,} {typical_direction} than the reference of "
            f"about {round_rentals_to_ten(reference_prediction):,}.",
            *reasons,
            f"- **Net difference:** about {abs(net_difference):,} {net_direction} "
            "rentals than the reference.",
        ]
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
            "It averages the previous four same-hour observations and does not "
            "adjust for holidays, weather, or trends."
        )
    elif model_name == "SARIMAX":
        mechanism = (
            "It follows daily and weekly patterns plus known calendar effects. It "
            "does not use recent rentals or weather."
        )
    else:
        raise ValueError(f"No direct mechanism description is defined for {model_name!r}.")
    return (
        f"At {hour_label}, {model_name} expects about {round_rentals_to_ten(prediction):,} "
        f"rentals, about {round_rentals_to_ten(abs(difference))} {direction} the typical "
        f"same-weekday hour of about {round_rentals_to_ten(reference):,}. {mechanism}"
    )


def hour_label(hour: int) -> str:
    timestamp = pd.Timestamp("2000-01-01") + pd.Timedelta(hours=hour)
    return timestamp.strftime("%I %p").lstrip("0")
