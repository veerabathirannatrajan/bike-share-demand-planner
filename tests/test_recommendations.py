from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recommendations import forecast_recommendation, rebalancing_windows  # noqa: E402


def _forecast() -> pd.DataFrame:
    day = pd.Timestamp("2012-12-04")
    frame = pd.DataFrame(
        {
            "datetime": [day + pd.Timedelta(hours=hour) for hour in range(24)],
            "prediction": [100.0] * 24,
        }
    )
    frame.loc[0, "prediction"] = 400.0
    frame.loc[8, "prediction"] = 450.0
    frame.loc[17, "prediction"] = 500.0
    return frame


def test_recommendation_schedules_peak_windows_and_extra_buffer() -> None:
    message = forecast_recommendation(_forecast(), reference_total=2900.0, reliability="High")

    assert "11 PM the previous day for the 12 AM peak window" in message
    assert "about 400 rentals expected across those peaks" in message
    assert "at 7 AM for the 8 AM peak window" in message
    assert "at 4 PM for the 5 PM peak window" in message
    assert "Add an extra fleet buffer" in message
    assert "Re-check the plan at 7 AM" in message


def test_adjacent_peak_hours_merge_into_one_window() -> None:
    day = _forecast()
    day.loc[16, "prediction"] = 490.0
    day.loc[17, "prediction"] = 500.0
    day.loc[8, "prediction"] = 450.0

    windows = rebalancing_windows(day)

    merged = next(window for window in windows if window.peak_hours == (16, 17))
    assert merged.start_hour == 15
    assert merged.end_hour == 18
    assert merged.expected_rentals == 990.0
def test_low_reliability_adds_buffer_even_when_demand_is_not_high() -> None:
    message = forecast_recommendation(_forecast(), reference_total=5000.0, reliability="Low")

    assert "Add an extra fleet buffer because reliability is Low" in message
    assert "Re-check the plan at 7 AM" in message


def test_normal_high_reliability_day_does_not_add_buffer_or_recheck() -> None:
    message = forecast_recommendation(_forecast(), reference_total=4000.0, reliability="High")

    assert "Add an extra fleet buffer" not in message
    assert "Re-check the plan at 7 AM" not in message


def test_holiday_recommendation_uses_smaller_later_topups_and_rechecks() -> None:
    message = forecast_recommendation(
        _forecast(),
        reference_total=4000.0,
        reliability="Medium",
        holiday=True,
    )

    assert "smaller top-ups" in message
    assert "30 minutes before each forecast peak" in message
    assert "Keep an extra fleet buffer" in message
    assert "re-check at 7 AM" in message
