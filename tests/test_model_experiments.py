from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from forecasting import calendar_lookup, rolling_forecast  # noqa: E402
from model_experiments import (  # noqa: E402
    add_christmas_calendar_features,
    create_assumed_weather_table,
    external_weather_table_for_level,
)
from run_validation_experiments import select_validation_candidate  # noqa: E402


def test_christmas_calendar_features_are_known_and_cover_december_window() -> None:
    frame = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                [
                    "2012-12-23",
                    "2012-12-24",
                    "2012-12-25",
                    "2012-12-26",
                    "2013-01-01",
                    "2013-01-02",
                ]
            )
        }
    )

    result = add_christmas_calendar_features(frame)

    assert result["christmas_window"].tolist() == [0, 1, 1, 1, 1, 0]
    assert result["days_to_christmas"].tolist() == [2, 1, 0, -1, -7, -8]


def test_assumed_weather_is_reproducible_and_has_expected_category_accuracy() -> None:
    timestamps = pd.date_range("2012-01-01", periods=24 * 120, freq="h")
    raw = pd.DataFrame(
        {
            "datetime": timestamps,
            "temp": np.linspace(0.1, 0.9, len(timestamps)),
            "hum": np.linspace(0.2, 0.8, len(timestamps)),
            "windspeed": np.linspace(0.05, 0.4, len(timestamps)),
            "weathersit": np.repeat(np.arange(120) % 4 + 1, 24),
        }
    )

    first = create_assumed_weather_table(raw, seed=2025)
    second = create_assumed_weather_table(raw, seed=2025)
    features = external_weather_table_for_level(first, 1)

    pd.testing.assert_frame_equal(first, second)
    category_accuracy = (
        features["weather_condition_1x"].to_numpy()
        == raw["weathersit"].to_numpy()
    ).mean()
    assert 0.65 <= category_accuracy <= 0.75
    assert "weathersit" not in features
    assert np.isfinite(features.drop(columns="datetime").to_numpy()).all()


def test_assumed_weather_table_covers_missing_source_hours() -> None:
    timestamps = pd.date_range("2012-01-01", periods=24 * 3, freq="h")
    raw = pd.DataFrame(
        {
            "datetime": timestamps.delete(31),
            "temp": 0.5,
            "hum": 0.5,
            "windspeed": 0.2,
            "weathersit": 1,
        }
    )

    table = create_assumed_weather_table(raw)

    assert pd.DatetimeIndex(table["datetime"]).equals(timestamps)
    assert not table.isna().any().any()


def test_external_forecast_table_is_explicit_and_future_poisoning_safe() -> None:
    timestamps = pd.date_range("2020-01-01", periods=24 * 16, freq="h")
    raw = pd.DataFrame(
        {
            "datetime": timestamps,
            "cnt": np.arange(len(timestamps), dtype=float),
            "weathersit": np.ones(len(timestamps), dtype=int),
            "temp": np.full(len(timestamps), 0.5),
            "hum": np.full(len(timestamps), 0.5),
            "windspeed": np.full(len(timestamps), 0.2),
            "season": np.ones(len(timestamps), dtype=int),
            "holiday": np.zeros(len(timestamps), dtype=int),
            "workingday": (timestamps.day_of_week < 5).astype(int),
        }
    )
    target = pd.Timestamp("2020-01-16")
    external = pd.DataFrame(
        {
            "datetime": timestamps,
            "temp_c_1x": np.full(len(timestamps), 18.0),
        }
    )

    class ExplicitForecastModel:
        def predict(self, features: pd.DataFrame) -> np.ndarray:
            return features["lag_168"].to_numpy() + features["temp_c_1x"].to_numpy()

    expected = rolling_forecast(
        ExplicitForecastModel(),
        raw,
        calendar_lookup(raw),
        target,
        target,
        feature_columns=["lag_168", "temp_c_1x"],
        external_input_table=external,
    )
    poisoned = raw.copy()
    future = poisoned["datetime"] >= target
    poisoned.loc[future, ["cnt", "weathersit", "temp", "hum", "windspeed"]] = -999
    after_poison = rolling_forecast(
        ExplicitForecastModel(),
        poisoned,
        calendar_lookup(poisoned),
        target,
        target,
        feature_columns=["lag_168", "temp_c_1x"],
        external_input_table=external,
    )

    np.testing.assert_array_equal(
        expected["prediction"].to_numpy(),
        after_poison["prediction"].to_numpy(),
    )


def test_external_forecast_table_rejects_observed_weather_fields() -> None:
    timestamps = pd.date_range("2020-01-01", periods=24, freq="h")
    raw = pd.DataFrame(
        {
            "datetime": timestamps,
            "cnt": np.ones(24),
            "season": 1,
            "holiday": 0,
            "workingday": 1,
        }
    )

    with pytest.raises(ValueError, match="observed outcomes"):
        rolling_forecast(
            object(),
            raw,
            calendar_lookup(raw),
            timestamps[0].normalize(),
            timestamps[0].normalize(),
            feature_columns=["weathersit"],
            external_input_table=pd.DataFrame(
                {"datetime": timestamps, "weathersit": np.ones(24)}
            ),
        )


def test_candidate_selection_requires_validation_gain_outside_noise_and_safe_inputs() -> None:
    results = pd.DataFrame(
        [
            {
                "Model": "CatBoost (production)",
                "MAE": 45.0,
                "Runtime (seconds)": 10.0,
                "Paired daily-MAE 95% high": 0.0,
                "Selection eligible": True,
                "Leakage safe": True,
                "Test MAE": 1.0,
            },
            {
                "Model": "Within-noise candidate",
                "MAE": 40.0,
                "Runtime (seconds)": 2.0,
                "Paired daily-MAE 95% high": 0.1,
                "Selection eligible": True,
                "Leakage safe": True,
                "Test MAE": 999.0,
            },
            {
                "Model": "Leakage candidate",
                "MAE": 30.0,
                "Runtime (seconds)": 1.0,
                "Paired daily-MAE 95% high": -1.0,
                "Selection eligible": True,
                "Leakage safe": False,
                "Test MAE": 0.0,
            },
            {
                "Model": "Adoptable candidate",
                "MAE": 44.0,
                "Runtime (seconds)": 3.0,
                "Paired daily-MAE 95% high": -0.1,
                "Selection eligible": True,
                "Leakage safe": True,
                "Test MAE": 9999.0,
            },
        ]
    )

    assert select_validation_candidate(results) == "Adoptable candidate"
