"""Counterfactual checks for grouped CatBoost explanations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from explanations import MIN_CITED_EFFECT, driver_groups_for
from forecasting import FEATURES, WEATHER_FEATURES, calendar_lookup, create_daily_features


def identical_reference_groups(
    selected_features: pd.DataFrame,
    reference_features: pd.DataFrame,
    feature_names: list[str] | None = None,
) -> set[str]:
    """Return groups whose selected inputs equal the comparable-hour mean."""

    if len(selected_features) != 1 or reference_features.empty:
        raise ValueError("Provide one selected row and at least one reference row.")
    model_features = feature_names or FEATURES
    groups = driver_groups_for(model_features)
    selected = selected_features.loc[:, model_features].astype(float)
    reference = reference_features.loc[:, model_features].astype(float)
    return {
        group
        for group, members in groups.items()
        if np.allclose(
            selected.loc[:, list(members)].to_numpy(dtype=float)[0],
            reference.loc[:, list(members)].mean().to_numpy(dtype=float),
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        )
    }


def counterfactual_group_effects(
    model,
    selected_features: pd.DataFrame,
    reference_features: pd.DataFrame,
    feature_names: list[str] | None = None,
    *,
    groups_to_evaluate: Sequence[str] | None = None,
) -> tuple[float, dict[str, float]]:
    """Re-predict after replacing each group with its comparable-hour reference."""

    if len(selected_features) != 1 or reference_features.empty:
        raise ValueError("Provide one selected row and at least one reference row.")
    model_features = feature_names or FEATURES
    groups = driver_groups_for(model_features)
    selected_groups = list(groups_to_evaluate) if groups_to_evaluate is not None else list(groups)
    unknown_groups = set(selected_groups) - set(groups)
    if unknown_groups:
        raise ValueError(f"Unknown counterfactual groups: {sorted(unknown_groups)}")
    selected = selected_features.loc[:, model_features].astype(float).copy()
    reference = reference_features.loc[:, model_features]
    original_prediction = float(np.clip(model.predict(selected)[0], 0, None))
    effects: dict[str, float] = {}

    for group in selected_groups:
        members = groups[group]
        counterfactual = selected.copy()
        for feature in members:
            counterfactual[feature] = float(reference[feature].mean())
        counterfactual_prediction = float(
            np.clip(model.predict(counterfactual)[0], 0, None)
        )
        effects[group] = original_prediction - counterfactual_prediction

    return original_prediction, effects


def summarize_group_counterfactuals(
    records: pd.DataFrame,
    minimum_effect: float = MIN_CITED_EFFECT,
) -> pd.DataFrame:
    """Summarize claimed-versus-re-predicted effects by operator-facing group."""

    required = {"group", "claimed_effect", "repredicted_effect"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Counterfactual audit is missing columns: {sorted(missing)}")

    rows = records.loc[
        records["claimed_effect"].abs() >= minimum_effect
    ].copy()
    if "identical_to_reference" not in rows:
        rows["identical_to_reference"] = False

    summaries: list[dict[str, float | int | str]] = []
    for group, group_rows in rows.groupby("group", sort=False):
        applicable = group_rows.loc[~group_rows["identical_to_reference"].astype(bool)]
        claimed = applicable["claimed_effect"].to_numpy(dtype=float)
        repredicted = applicable["repredicted_effect"].to_numpy(dtype=float)
        finite = np.isfinite(claimed) & np.isfinite(repredicted)
        claimed = claimed[finite]
        repredicted = repredicted[finite]
        correlation: float | str = "Not applicable"
        if len(claimed) > 1 and np.std(claimed) > 0 and np.std(repredicted) > 0:
            correlation = float(np.corrcoef(claimed, repredicted)[0, 1])
        sign_agreement = (
            float(np.mean(np.sign(claimed) == np.sign(repredicted)) * 100)
            if len(claimed)
            else "Not applicable"
        )
        mae = (
            float(np.mean(np.abs(claimed - repredicted)))
            if len(claimed)
            else "Not applicable"
        )
        summaries.append(
            {
                "Group": str(group),
                "Sign agreement (%)": sign_agreement,
                "Correlation": correlation,
                "MAE (rentals)": mae,
                "Comparisons": int(len(claimed)),
                "Not applicable": int(group_rows["identical_to_reference"].astype(bool).sum()),
            }
        )
    return pd.DataFrame(summaries)


def future_poisoning_test(
    raw: pd.DataFrame,
    target_date: str | pd.Timestamp,
) -> dict[str, object]:
    """Verify future rental counts and weather cannot change target-day features."""

    target = pd.Timestamp(target_date).normalize()
    if not (raw["datetime"] < target).any():
        raise ValueError("The leakage check needs historical rows before the target date.")
    if "weathersit" not in raw:
        raise ValueError("The source data is missing the weather column.")

    calendar = calendar_lookup(raw)
    forecast_features = [*FEATURES, *WEATHER_FEATURES]
    original = create_daily_features(raw, target, calendar).loc[:, forecast_features]
    poisoned = raw.copy()
    future = poisoned["datetime"] >= target
    poisoned.loc[future, "cnt"] = 9_999_999
    poisoned.loc[future, "weathersit"] = -999
    after_poison = create_daily_features(poisoned, target, calendar).loc[
        :, forecast_features
    ]

    changed = [
        feature
        for feature in forecast_features
        if not np.allclose(
            original[feature].to_numpy(dtype=float),
            after_poison[feature].to_numpy(dtype=float),
            rtol=0,
            atol=0,
            equal_nan=True,
        )
    ]
    return {
        "passed": not changed,
        "target_date": target,
        "features_checked": len(forecast_features),
        "changed_features": changed,
    }
