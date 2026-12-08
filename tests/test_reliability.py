from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reliability import (  # noqa: E402
    abnormal_demand_dates,
    forecast_time_signals,
    reliability_badge,
    validation_band_report,
)
from explanations import select_reference_dates  # noqa: E402
from forecasting import load_hourly_data  # noqa: E402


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

    training = raw.loc[raw["datetime"] < dates[0]]
    report = validation_band_report(forecast, raw, training)

    assert report["unusual_width"] >= report["normal_width"]
    assert report["observed_rows"] == 120
    assert 0 <= report["coverage_percent"] <= 100


def test_prior_week_abnormal_demand_flags_november_6_and_excludes_october_30() -> None:
    root = Path(__file__).resolve().parents[1]
    raw = load_hourly_data(root)
    training = pd.read_csv(root / "data" / "processed" / "train.csv")
    training["datetime"] = pd.to_datetime(training["datetime"])

    oct_29 = forecast_time_signals(raw, "2012-10-29", training)
    oct_30 = forecast_time_signals(raw, "2012-10-30", training)
    nov_6 = forecast_time_signals(raw, "2012-11-06", training)

    assert oct_29["abnormal_prior_week_demand"] is False
    assert oct_30["abnormal_prior_week_demand"] is False
    assert oct_29["abnormal_recent_demand"] is True
    assert oct_30["abnormal_recent_demand"] is True
    assert nov_6["abnormal_prior_week_demand"] is True
    assert nov_6["abnormal_recent_demand"] is False
    assert nov_6["prior_week_demand_ratio"] == pytest.approx(1096 / 4687)
    assert reliability_badge(oct_29)[0] == "Medium"
    assert reliability_badge(oct_30)[0] == "Medium"
    assert reliability_badge(nov_6)[0] == "Medium"

    excluded = abnormal_demand_dates(raw, training, "2012-11-06")
    history = training.loc[:, ["datetime", "holiday", "cnt"]].copy()
    history["prediction"] = history["cnt"]
    references = select_reference_dates(
        history,
        "2012-11-06",
        excluded_dates=excluded,
    )

    assert pd.Timestamp("2012-10-29") in excluded
    assert pd.Timestamp("2012-10-30") in excluded
    assert pd.Timestamp("2012-10-30") not in references
    assert len(references) == 8
    assert max(references) == pd.Timestamp("2012-10-23")
