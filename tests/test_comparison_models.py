from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecasting import calendar_lookup, rolling_forecast  # noqa: E402
from run_pipeline import (  # noqa: E402
    last_week_same_hour_forecast,
    paired_daily_mae_interval,
    sarimax_exogenous_features,
)


def test_sarimax_regressors_use_known_calendar_and_daily_weekly_cycles() -> None:
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    calendar = pd.DataFrame(
        {
            "season": [1, 2],
            "holiday": [1, 0],
            "workingday": [0, 1],
        },
        index=dates,
    )
    timestamps = pd.DatetimeIndex([dates[0], dates[0] + pd.Timedelta(hours=6), dates[1]])

    exogenous = sarimax_exogenous_features(timestamps, calendar)

    assert exogenous.shape == (3, 17)
    assert exogenous.loc[timestamps[0], "holiday"] == 1
    assert exogenous.loc[timestamps[0], "workingday"] == 0
    assert exogenous.loc[timestamps[2], "season_2"] == 1
    assert exogenous.loc[timestamps[0], "daily_sin_1"] == 0
    assert exogenous.loc[timestamps[1], "daily_sin_1"] == 1
    assert not any("weather" in column for column in exogenous.columns)


def test_same_hour_last_week_baseline_uses_only_the_weekly_lag() -> None:
    timestamps = pd.date_range("2020-01-01", periods=24 * 21, freq="h")
    raw = pd.DataFrame(
        {
            "datetime": timestamps,
            "cnt": np.arange(len(timestamps), dtype=float),
            "season": 1,
            "holiday": 0,
            "workingday": (timestamps.day_of_week < 5).astype(int),
        }
    )
    target = pd.Timestamp("2020-01-22")
    calendar = calendar_lookup(raw)

    forecast = last_week_same_hour_forecast(raw, calendar, target, target)

    expected = raw.set_index("datetime")["cnt"].reindex(
        forecast["datetime"] - pd.Timedelta(days=7)
    )
    np.testing.assert_allclose(forecast["prediction"].to_numpy(), expected.to_numpy())


def test_oracle_weather_forecast_is_explicit_and_uses_target_weather() -> None:
    timestamps = pd.date_range("2020-01-01", periods=24 * 16, freq="h")
    raw = pd.DataFrame(
        {
            "datetime": timestamps,
            "cnt": np.arange(len(timestamps), dtype=float),
            "weathersit": np.repeat(np.arange(len(timestamps) // 24) % 4 + 1, 24),
            "season": 1,
            "holiday": 0,
            "workingday": (timestamps.day_of_week < 5).astype(int),
        }
    )
    target = pd.Timestamp("2020-01-16")
    calendar = calendar_lookup(raw)

    class OracleWeather:
        def predict(self, features: pd.DataFrame) -> np.ndarray:
            return features["weathersit"].to_numpy(dtype=float)

    forecast = rolling_forecast(
        OracleWeather(),
        raw,
        calendar,
        target,
        target,
        feature_columns=["weathersit"],
        oracle_weather=True,
    )

    assert forecast["prediction"].nunique() == 1
    assert forecast["prediction"].iloc[0] == raw.loc[
        raw["datetime"].dt.normalize() == target, "weathersit"
    ].iloc[0]


def test_paired_daily_mae_bootstrap_is_zero_for_identical_forecasts() -> None:
    timestamps = pd.date_range("2020-01-01", periods=24 * 3, freq="h")
    selected = pd.DataFrame(
        {
            "datetime": timestamps,
            "cnt": np.arange(len(timestamps), dtype=float),
            "prediction": np.arange(len(timestamps), dtype=float) + 2,
        }
    )
    candidate = selected.copy()

    mean, lower, upper = paired_daily_mae_interval(
        candidate,
        selected,
        bootstrap_samples=100,
    )

    np.testing.assert_allclose([mean, lower, upper], [0.0, 0.0, 0.0])
