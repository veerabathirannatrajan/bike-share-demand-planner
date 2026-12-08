from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from explanation_audit import (  # noqa: E402
    counterfactual_group_effects,
    future_poisoning_test,
    identical_reference_groups,
    summarize_group_counterfactuals,
)
from explanations import DRIVER_GROUPS, driver_groups_for  # noqa: E402
from explanations import grouped_shap_deltas  # noqa: E402
from forecasting import FEATURES, WEATHER_FEATURES  # noqa: E402


class SumModel:
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return features[FEATURES].sum(axis=1).to_numpy()


class FullFeatureSumModel:
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return features.sum(axis=1).to_numpy()


def test_group_counterfactual_reprediction_replaces_only_that_group() -> None:
    selected = pd.DataFrame([{feature: 0.0 for feature in FEATURES}])
    selected.loc[0, list(DRIVER_GROUPS["Time of day"])] = 1.0
    reference = pd.DataFrame([{feature: 0.0 for feature in FEATURES}])

    original, effects = counterfactual_group_effects(SumModel(), selected, reference)

    assert original == len(DRIVER_GROUPS["Time of day"])
    assert effects["Time of day"] == original
    assert all(value == 0 for group, value in effects.items() if group != "Time of day")

    _, selected_effect = counterfactual_group_effects(
        SumModel(),
        selected,
        reference,
        groups_to_evaluate=["Time of day"],
    )
    assert selected_effect == {"Time of day": original}


def test_identical_driver_inputs_are_marked_not_applicable() -> None:
    selected = pd.DataFrame([{feature: 0.0 for feature in FEATURES}])
    reference = pd.DataFrame([{feature: 0.0 for feature in FEATURES} for _ in range(8)])

    identical_groups = identical_reference_groups(selected, reference)

    assert identical_groups == set(driver_groups_for(FEATURES))

def test_past_only_weather_is_grouped_and_counterfactually_repredicted() -> None:
    model_features = [*FEATURES, *WEATHER_FEATURES]
    selected = pd.DataFrame([{feature: 0.0 for feature in model_features}])
    selected.loc[0, WEATHER_FEATURES] = 1.0
    reference = pd.DataFrame(
        [{feature: 0.0 for feature in model_features} for _ in range(8)]
    )
    selected_shap = {feature: 0.0 for feature in model_features}
    selected_shap.update({feature: 1.0 for feature in WEATHER_FEATURES})
    reference_shap = [
        {feature: 0.0 for feature in model_features} for _ in range(8)
    ]

    effects = grouped_shap_deltas(
        selected_shap,
        reference_shap,
        100.0 + len(WEATHER_FEATURES),
        [100.0] * 8,
        feature_names=model_features,
    )
    original, repredicted = counterfactual_group_effects(
        FullFeatureSumModel(),
        selected,
        reference,
        model_features,
    )

    assert effects["Recent weather"] == len(WEATHER_FEATURES)
    assert original == len(WEATHER_FEATURES)
    assert repredicted["Recent weather"] == original


def test_group_counterfactual_summary_reports_sign_correlation_and_mae() -> None:
    rows = pd.DataFrame(
        {
            "group": ["Recent demand", "Recent demand", "Time of year"],
            "claimed_effect": [20.0, -30.0, 18.0],
            "repredicted_effect": [30.0, -40.0, np.nan],
            "identical_to_reference": [False, False, True],
        }
    )

    summary = summarize_group_counterfactuals(rows).set_index("Group")

    assert summary.loc["Recent demand", "Sign agreement (%)"] == pytest.approx(100.0)
    assert summary.loc["Recent demand", "Correlation"] == pytest.approx(1.0)
    assert summary.loc["Recent demand", "MAE (rentals)"] == pytest.approx(10.0)
    assert summary.loc["Time of year", "Correlation"] == "Not applicable"
    assert summary.loc["Time of year", "Sign agreement (%)"] == "Not applicable"
    assert summary.loc["Time of year", "MAE (rentals)"] == "Not applicable"
    assert summary.loc["Time of year", "Comparisons"] == 0
    assert summary.loc["Time of year", "Not applicable"] == 1


def test_future_poisoning_does_not_change_forecast_time_features() -> None:
    datetimes = pd.date_range("2020-01-01", periods=24 * 35, freq="h")
    raw = pd.DataFrame(
        {
            "datetime": datetimes,
            "cnt": np.arange(len(datetimes), dtype=float),
            "weathersit": np.ones(len(datetimes), dtype=int),
            "season": np.ones(len(datetimes), dtype=int),
            "holiday": np.zeros(len(datetimes), dtype=int),
            "workingday": (datetimes.day_of_week < 5).astype(int),
        }
    )

    result = future_poisoning_test(raw, "2020-01-25")

    assert result["passed"] is True
    assert result["features_checked"] == len(FEATURES) + len(WEATHER_FEATURES)
    assert result["changed_features"] == []
