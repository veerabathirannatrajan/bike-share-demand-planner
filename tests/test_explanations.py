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
    assert sum(effects.values()) == pytest.approx(selected_prediction - 100.0)
    paragraph = grouped_peak_paragraph(
        "5 PM",
        140.0,
        100.0,
        {
            "Time of day": 34.0,
            "Day type": 26.0,
            "Same time last week": 22.0,
            "Recent demand": 18.0,
            "Time of year": -41.0,
            "Recent weather": -19.0,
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
    assert "Why 5 PM is a peak" in paragraph
    assert "average hourly output of about 100" in paragraph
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


def test_citations_filter_at_fifteen_and_keep_top_three_positive_two_negative() -> None:
    effects = {
        "Time of day": 31.0,
        "Day type": 26.0,
        "Same time last week": 21.0,
        "Recent demand": 18.0,
        "Time of year": -41.0,
        "Recent weather": -19.0,
        "Small positive": 14.9,
        "Small negative": -14.9,
    }

    cited = cited_driver_effects(effects)

    assert cited == {
        "Time of day": 31.0,
        "Day type": 26.0,
        "Same time last week": 21.0,
        "Time of year": -41.0,
        "Recent weather": -19.0,
    }


def test_day_paragraph_lists_three_positive_and_two_negative_cited_drivers() -> None:
    reference_dates = pd.date_range("2012-09-05", periods=8, freq="7D")
    paragraph = day_level_paragraph(
        "CatBoost",
        "2012-11-07",
        2500.0,
        2400.0,
        reference_dates,
        {
            "Time of day": 31.0,
            "Day type": 26.0,
            "Same time last week": 21.0,
            "Recent demand": 18.0,
            "Time of year": -41.0,
            "Recent weather": -19.0,
            "Tiny group": 10.0,
        },
    )

    assert paragraph.count("more rentals because") == 3
    assert paragraph.count("fewer rentals because") == 2
    assert "November is usually quieter than September and October" in paragraph
    assert "about 10.0" not in paragraph
    assert "Overall, about 100 more rentals than typical." in paragraph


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
        ["latest_observed_weather", "prior_week_weather_mode", "prior_week_weather_frequency"]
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
        {"Recent demand": 47.0, "Time of year": -26.0},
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
