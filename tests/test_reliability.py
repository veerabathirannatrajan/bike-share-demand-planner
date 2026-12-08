from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reliability import (  # noqa: E402
    forecast_time_signals,
    reliability_badge,
    validation_band_report,
)


def _raw_history(start: str, days: int) -> pd.DataFrame:
    rows = []
    for day in pd.date_range(start, periods=days, freq="D"):
        for hour in range(24):
            rows.append(
                {
                    "datetime": day + pd.Timedelta(hours=hour),
                    "cnt": 100 + hour,
                    "holiday": 0,
                    "weathersit": 1,
                }
            )
    return pd.DataFrame(rows)


def test_forecast_signals_ignore_target_and_future_targets_and_weather() -> None:
    target = pd.Timestamp("2020-03-01")
    raw = _raw_history("2020-01-01", 75)
    original = forecast_time_signals(raw, target)
    poisoned = raw.copy()
    future = poisoned["datetime"] >= target
    poisoned.loc[future, "cnt"] = 1_000_000
    poisoned.loc[future, "weathersit"] = 4

    assert forecast_time_signals(poisoned, target) == original


def test_badge_uses_only_known_risk_flags_and_reports_reason() -> None:
    level, reasons = reliability_badge(
        {
            "is_holiday": False,
            "adjacent_holiday": True,
            "rare_recent_weather": True,
            "recent_weather_code": 4,
            "recent_weather_frequency": 0.02,
            "abnormal_recent_demand": False,
            "prior_day_total": 2400.0,
            "training_sample_days": 12,
        }
    )

    assert level == "Low"
    assert any("adjacent to a known holiday" in reason for reason in reasons)
    assert any("tomorrow's weather is unknown" in reason for reason in reasons)


def test_unusual_planning_band_is_not_narrower_and_reports_coverage() -> None:
    raw = _raw_history("2020-01-01", 75)
    dates = pd.date_range("2020-02-15", periods=5, freq="D")
    forecast = pd.DataFrame(
        [
            {
                "datetime": day + pd.Timedelta(hours=hour),
                "prediction": 100.0,
                "cnt": 100.0 + (hour if day.day % 2 else -hour),
            }
            for day in dates
            for hour in range(24)
        ]
    )

    report = validation_band_report(forecast, raw)

    assert report["unusual_width"] >= report["normal_width"]
    assert report["observed_rows"] == 120
    assert 0 <= report["coverage_percent"] <= 100
