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
    holiday_backtest_summary,
    planning_band_half_widths,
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
                    "workingday": int(day.day_of_week < 5),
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
    report = validation_band_report(
        forecast,
        raw,
        training,
        report_forecast=forecast,
    )

    assert report["unusual_width"] >= report["normal_width"]
    assert report["observed_rows"] == 120
    assert 0 <= report["coverage_percent"] <= 100
    assert 0 <= report["validation_peak_coverage_percent"] <= 100
    assert report["report_coverage"]["overall_coverage_percent"] == pytest.approx(
        report["coverage_percent"]
    )
    assert set(report["width_multipliers"]) == {
        "ordinary_peak",
        "ordinary_off_peak",
        "unusual_peak",
        "unusual_off_peak",
    }


def test_planning_band_is_hour_scaled_and_uses_peak_specific_calibration() -> None:
    day = pd.DataFrame(
        {
            "datetime": pd.date_range("2020-03-01", periods=5, freq="h"),
            "prediction": [0.0, 100.0, 200.0, 300.0, 400.0],
        }
    )
    report = {
        "width_multipliers": {
            "ordinary_peak": 0.1,
            "ordinary_off_peak": 0.2,
            "unusual_peak": 0.3,
            "unusual_off_peak": 0.4,
        }
    }

    widths = planning_band_half_widths(day, report, "High")

    assert widths.iloc[0] == 0
    assert widths.iloc[1] == pytest.approx(20.0)
    assert widths.iloc[2] == pytest.approx(20.0)
    assert widths.iloc[4] == pytest.approx(40.0)


def test_december_4_uses_ordinary_band_and_reports_its_observed_coverage() -> None:
    root = Path(__file__).resolve().parents[1]
    raw = load_hourly_data(root)
    training = pd.read_csv(
        root / "data" / "processed" / "train.csv",
        parse_dates=["datetime"],
    )
    validation = pd.read_csv(
        root / "outputs" / "catboost_validation.csv",
        parse_dates=["datetime"],
    )
    final_test = pd.read_csv(
        root / "outputs" / "final_test_forecasts.csv",
        parse_dates=["datetime"],
    )
    validation_dates = pd.to_datetime(validation["datetime"]).dt.normalize().unique()
    test_dates = pd.to_datetime(final_test["datetime"]).dt.normalize().unique()
    validation_signals = {
        pd.Timestamp(day): forecast_time_signals(raw, day, training)
        for day in validation_dates
    }
    test_signals = {
        pd.Timestamp(day): forecast_time_signals(raw, day, training)
        for day in test_dates
    }

    bands = validation_band_report(
        validation,
        raw,
        training,
        signals_by_date=validation_signals,
        report_forecast=final_test,
        report_signals_by_date=test_signals,
    )
    day = final_test.loc[
        pd.to_datetime(final_test["datetime"]).dt.normalize()
        == pd.Timestamp("2012-12-04")
    ].copy()
    level, _ = reliability_badge(test_signals[pd.Timestamp("2012-12-04")])
    day["half_width"] = planning_band_half_widths(day, bands, level)
    day["peak"] = day.index.isin(day.nlargest(3, "prediction").index)
    day["covered"] = (day["prediction"] - day["cnt"]).abs() <= day["half_width"]

    assert level == "High"
    assert int(day["covered"].sum()) == 15
    assert int(day.loc[day["peak"], "covered"].sum()) == 2
    assert bands["report_coverage"]["observed_rows"] == 670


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


def test_holiday_season_flags_requested_dates_and_keeps_december_22_distinct() -> None:
    root = Path(__file__).resolve().parents[1]
    raw = load_hourly_data(root)
    training = pd.read_csv(root / "data" / "processed" / "train.csv")
    training["datetime"] = pd.to_datetime(training["datetime"])

    expected = {
        "2012-12-22": ("Medium", False),
        "2012-12-24": ("Low", True),
        "2012-12-26": ("Low", True),
        "2012-12-27": ("Low", True),
        "2012-12-29": ("Low", True),
        "2012-12-31": ("Low", True),
    }
    for day, (level, is_season) in expected.items():
        signals = forecast_time_signals(raw, day, training)
        assert reliability_badge(signals)[0] == level
        assert signals["holiday_season"] is is_season


def test_holiday_backtest_summary_reports_error_and_signed_bias() -> None:
    summary = holiday_backtest_summary(
        pd.DataFrame(
            {
                "daily_absolute_error_percent": [10.0, 30.0],
                "daily_signed_error_percent": [10.0, -20.0],
                "peak_signed_error_percent": [20.0, 40.0],
            }
        )
    )

    assert summary == {
        "days": 2,
        "mean_absolute_daily_error_percent": 20.0,
        "mean_signed_daily_error_percent": -5.0,
        "mean_signed_peak_error_percent": 30.0,
        "median_signed_peak_error_percent": 30.0,
    }


def test_holiday_backtest_artifact_is_out_of_sample_and_matches_measured_evidence() -> None:
    root = Path(__file__).resolve().parents[1]
    backtest = pd.read_csv(root / "outputs" / "holiday_backtest.csv")

    summary = holiday_backtest_summary(backtest)

    assert summary["days"] == 8
    assert summary["mean_absolute_daily_error_percent"] == pytest.approx(19.5, abs=0.05)
    assert summary["mean_signed_daily_error_percent"] == pytest.approx(8.6, abs=0.05)
    assert summary["mean_signed_peak_error_percent"] == pytest.approx(40.6, abs=0.05)
    assert backtest["training_rows"].gt(0).all()
