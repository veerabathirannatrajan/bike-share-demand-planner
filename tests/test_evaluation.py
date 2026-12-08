from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation import daily_forecast_errors, paired_forecast_metrics  # noqa: E402


def test_paired_metrics_use_only_common_observed_rows() -> None:
    datetimes = pd.date_range("2020-01-01", periods=3, freq="h")
    selected = pd.DataFrame(
        {
            "datetime": datetimes,
            "cnt": [100.0, 200.0, float("nan")],
            "prediction": [110.0, 250.0, 300.0],
        }
    )
    baseline = pd.DataFrame(
        {
            "datetime": datetimes,
            "cnt": [100.0, 200.0, float("nan")],
            "prediction": [90.0, 100.0, 50.0],
        }
    )

    metrics = paired_forecast_metrics(selected, baseline)

    assert metrics["selected"]["rows"] == 2
    assert metrics["baseline"]["rows"] == 2
    assert metrics["selected"]["MAE"] == pytest.approx(30.0)
    assert metrics["baseline"]["MAE"] == pytest.approx(55.0)
    assert metrics["improvement_percent"] == pytest.approx((55 - 30) / 55 * 100)


def test_paired_metrics_reject_inconsistent_actuals() -> None:
    frame = pd.DataFrame(
        {"datetime": pd.date_range("2020-01-01", periods=1), "cnt": [10], "prediction": [11]}
    )
    mismatched = frame.assign(cnt=12)

    with pytest.raises(ValueError, match="disagree on actual values"):
        paired_forecast_metrics(frame, mismatched)


def test_daily_errors_use_matching_observed_rows_and_sum_absolute_errors() -> None:
    datetimes = pd.to_datetime(
        ["2012-12-22 00:00", "2012-12-22 01:00", "2012-12-23 00:00"]
    )
    selected = pd.DataFrame(
        {
            "datetime": datetimes,
            "cnt": [100.0, 200.0, float("nan")],
            "prediction": [110.0, 260.0, 900.0],
        }
    )
    baseline = pd.DataFrame(
        {
            "datetime": datetimes,
            "cnt": [100.0, 200.0, float("nan")],
            "prediction": [90.0, 180.0, 700.0],
        }
    )

    daily = daily_forecast_errors(selected, baseline)

    assert len(daily) == 1
    assert daily.loc[0, "observed_hours"] == 2
    assert daily.loc[0, "selected_absolute_error"] == pytest.approx(70.0)
    assert daily.loc[0, "selected_mae"] == pytest.approx(35.0)
    assert daily.loc[0, "selected_rmse"] == pytest.approx((10**2 + 60**2) ** 0.5 / 2**0.5)
    assert daily.loc[0, "baseline_absolute_error"] == pytest.approx(30.0)
