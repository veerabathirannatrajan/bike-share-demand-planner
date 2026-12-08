from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from explanations import (  # noqa: E402
    day_level_paragraph,
    display_effects,
    cited_driver_effects,
    direct_model_peak_paragraph,
    format_rental_effect,
    grouped_peak_paragraph,
    grouped_shap_deltas,
    hour_label,
    driver_groups_for,
    select_reference_dates,
)
from forecasting import FEATURES  # noqa: E402


def _day_rows(day: pd.Timestamp, *, holiday: int = 0) -> list[dict]:
    return [
        {
            "datetime": day + pd.Timedelta(hours=hour),
            "holiday": holiday,
            "prediction": 100 + hour,
        }
        for hour in range(24)
    ]


def test_reference_uses_eight_latest_prior_nonholiday_weekdays() -> None:
    target = pd.Timestamp("2012-12-04")
    dates = pd.date_range(end=target - pd.Timedelta(days=7), periods=10, freq="7D")
    history = pd.DataFrame(
        [
            row
            for index, day in enumerate(dates)
            for row in _day_rows(day, holiday=int(index == 1))
        ]
    )
    history = pd.concat(
        [history, pd.DataFrame(_day_rows(target + pd.Timedelta(days=7)))],
        ignore_index=True,
    )

    selected = select_reference_dates(history, target)

    assert len(selected) == 8
    assert dates[1] not in selected
    assert max(selected) < target
    assert selected == sorted(selected)


def test_grouped_shap_effects_are_additive_to_reference_difference() -> None:
    selected_shap = {feature: 0.1 for feature in FEATURES}
    reference_shap = [{feature: 0.0 for feature in FEATURES} for _ in range(8)]
    reference_predictions = [100.0] * 8
    selected_prediction = 100.0 + len(FEATURES) * 0.1

    effects = grouped_shap_deltas(
        selected_shap,
        reference_shap,
        selected_prediction,
        reference_predictions,
    )

    assert set(effects) == set(driver_groups_for(FEATURES))
    assert set(effects) == {
        "Time of day",
        "Day type",
        "Same hour in previous weeks",
        "Same hour yesterday and the day before",
        "Overall recent demand level and trend",
        "Time of year",
    }
    assert sum(effects.values()) == pytest.approx(selected_prediction - 100.0)
    for group, members in driver_groups_for(FEATURES).items():
        assert effects[group] == pytest.approx(sum(selected_shap[name] for name in members))
    paragraph = grouped_peak_paragraph(
        "5 PM",
        140.0,
        100.0,
        {
            "Time of day": 34.0,
            "Day type": 26.0,
            "Same hour in previous weeks": 22.0,
            "Overall recent demand level and trend": 18.0,
            "Time of year": -41.0,
            "Same hour yesterday and the day before": -19.0,
            "Small positive": 14.9,
            "Small negative": -14.9,
        },
        target_date="2012-12-04",
        reference_dates=pd.date_range("2012-10-09", periods=8, freq="7D"),
        within_day_effects={
            "Time of day": 34.0,
            "Day type": 26.0,
            "Same time last week": 22.0,
            "Recent demand": 18.0,
            "Time of year": -41.0,
            "Recent weather": -19.0,
            "Small positive": 14.9,
            "Small negative": -14.9,
        },
        day_average_prediction=100.0,
    )
    assert "5 PM" in paragraph
    assert "**Why this hour is busy**" in paragraph
    assert "At 5 PM" in paragraph
    assert "day's average of about 100" in paragraph
    assert paragraph.count("**About 30 more rentals** because") == 4
    assert paragraph.count(
        "**Other small factors:** about 20 more rentals combined."
    ) == 2
    assert "Net difference:** about 40 more rentals" in paragraph
    assert "model assigns that difference" not in paragraph
    assert "14.9" not in paragraph
    day_peak_text, typical_text = paragraph.split(
        "**Compared with a typical", 1
    )
    typical_text = typical_text.split("**Net difference", 1)[0]
    for section in (day_peak_text, typical_text):
        cited = re.findall(
            r"\*\*About ([\d,]+) (more|fewer) rentals\*\* because",
            section,
        )
        other = re.search(
            r"\*\*Other small factors:\*\* about ([\d,]+) "
            r"(more|fewer) rentals combined",
            section,
        )
        displayed_total = sum(
            int(amount.replace(",", "")) * (1 if direction == "more" else -1)
            for amount, direction in cited
        )
        assert other is not None
        displayed_total += int(other.group(1).replace(",", "")) * (
            1 if other.group(2) == "more" else -1
        )
        assert displayed_total == 40


def test_display_rounding_does_not_assign_a_remainder_to_any_group() -> None:
    effects = {"Recent demand": 2.26, "Time of year": 1.26}

    displayed = display_effects(effects)

    assert displayed == {"Recent demand": 2.3, "Time of year": 1.3}
    assert sum(displayed.values()) != round(sum(effects.values()), 1)


def test_signed_rental_effects_use_plain_language_directions() -> None:
    assert format_rental_effect(-53.0) == "53.0 fewer rentals"
    assert format_rental_effect(-5.2) == "5.2 fewer rentals"
    assert format_rental_effect(8.3) == "8.3 more rentals"
    assert format_rental_effect(0.0) == "0.0 rentals"


def test_peak_text_uses_consistent_rounded_values_and_separate_headings() -> None:
    paragraph = grouped_peak_paragraph(
        "8 AM",
        581.0,
        586.0,
        {"Time of day": -5.0},
        target_date="2012-12-04",
        day_average_prediction=216.0,
        within_day_effects={"Time of day": 365.0},
    )

    assert (
        "At 8 AM, the forecast is about 580 rentals, compared with the day's "
        "average of about 220; that is about 360 higher."
    ) in paragraph
    assert "\n\n**Compared with a typical Tuesday at this hour**\n\n" in paragraph
    assert "About 580 rentals are expected, 10 fewer than the reference of about 590." in paragraph


def test_citations_filter_at_fifteen_and_keep_top_three_positive_two_negative() -> None:
    effects = {
        "Time of day": 31.0,
        "Day type": 26.0,
        "Same hour in previous weeks": 21.0,
        "Overall recent demand level and trend": 18.0,
        "Time of year": -41.0,
        "Same hour yesterday and the day before": -19.0,
        "Small positive": 14.9,
        "Small negative": -14.9,
    }

    cited = cited_driver_effects(effects)

    assert cited == {
        "Time of day": 31.0,
        "Day type": 26.0,
        "Same hour in previous weeks": 21.0,
        "Time of year": -41.0,
        "Same hour yesterday and the day before": -19.0,
    }


def test_day_paragraph_lists_three_positive_and_two_negative_cited_drivers() -> None:
    reference_dates = pd.date_range("2012-09-05", periods=8, freq="7D")
    paragraph = day_level_paragraph(
        "CatBoost",
        "2012-11-07",
        2500.0,
        2482.0,
        reference_dates,
        {
            "Time of day": 31.0,
            "Day type": 26.0,
            "Same hour in previous weeks": 21.0,
            "Overall recent demand level and trend": 18.0,
            "Time of year": -41.0,
            "Same hour yesterday and the day before": -19.0,
            "Tiny group": -18.0,
        },
    )

    assert paragraph.count("more rentals because") == 3
    assert paragraph.count("fewer rentals because") == 2
    assert "November is usually quieter than September and October" in paragraph
    assert "Other small factors: no net difference when combined." in paragraph
    assert "Overall, about 20 more rentals than typical." in paragraph
    displayed_reasons = re.findall(
        r"about ([\d,]+) (more|fewer) rentals because",
        paragraph,
    )
    displayed_total = sum(
        int(amount.replace(",", "")) * (1 if direction == "more" else -1)
        for amount, direction in displayed_reasons
    )
    net = re.search(
        r"Overall, about ([\d,]+) (more|fewer) rentals than typical",
        paragraph,
    )
    assert net is not None
    assert displayed_total == int(net.group(1).replace(",", "")) * (
        1 if net.group(2) == "more" else -1
    )


def test_explanation_text_uses_plain_labels_not_feature_tokens() -> None:
    selected_shap = {feature: 0.1 for feature in FEATURES}
    reference_shap = [{feature: 0.0 for feature in FEATURES} for _ in range(8)]
    effects = grouped_shap_deltas(
        selected_shap,
        reference_shap,
        103.7,
        [100.0] * 8,
    )
    reference_dates = pd.date_range("2012-10-09", periods=8, freq="7D")
    texts = [
        day_level_paragraph("CatBoost", "2012-12-04", 2480.0, 2400.0, reference_dates),
        grouped_peak_paragraph("5 PM", 103.7, 100.0, effects),
        direct_model_peak_paragraph("Seasonal Profile", "5 PM", 103.7, 100.0),
        direct_model_peak_paragraph("SARIMAX", "5 PM", 103.7, 100.0),
    ]
    banned_tokens = [feature for feature in FEATURES if "_" in feature]
    banned_tokens.extend(
        [
            "SHAP",
            "feature",
            "latest_observed_weather",
            "prior_week_weather_mode",
            "prior_week_weather_frequency",
            "recent rental activity",
        ]
    )

    for text in texts:
        for token in banned_tokens:
            assert re.search(rf"\b{re.escape(token)}\b", text, re.IGNORECASE) is None


def test_hour_labels_use_operator_clock_style() -> None:
    assert hour_label(17) == "5 PM"
    assert hour_label(0) == "12 AM"


def test_operator_rental_numbers_are_rounded_to_tens() -> None:
    reference_dates = pd.date_range("2012-09-05", periods=8, freq="7D")
    day_text = day_level_paragraph(
        "CatBoost",
        "2012-11-07",
        2517.0,
        2396.0,
        reference_dates,
        {"Overall recent demand level and trend": 47.0, "Time of year": -26.0},
    )
    peak_text = direct_model_peak_paragraph(
        "Seasonal Profile",
        "5 PM",
        663.0,
        618.0,
    )

    assert "2,520 rentals" in day_text
    assert "2,400" in day_text
    assert "about 50 more rentals" in day_text
    assert "about 30 fewer rentals" in day_text
    assert "about 660 rentals" in peak_text
    assert "about 50 above" in peak_text


def test_reference_selection_excludes_explicit_abnormal_dates() -> None:
    target = pd.Timestamp("2012-12-04")
    dates = pd.date_range(end=target - pd.Timedelta(days=7), periods=10, freq="7D")
    history = pd.DataFrame(
        [row for day in dates for row in _day_rows(day)]
    )
    selected = select_reference_dates(
        history,
        target,
        excluded_dates={dates[-1]},
    )

    assert dates[-1] not in selected
    assert len(selected) == 8
