"""Run preregistered model experiments without reading final-test scores.

Run from the repository root:
    .venv\\Scripts\\python.exe scripts\\run_validation_experiments.py

The separate --weather-test-report mode is report-only and must be run after
the validation selection has been saved.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import nnls
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation import forecast_metrics  # noqa: E402
from forecasting import (  # noqa: E402
    FEATURES,
    build_examples,
    calendar_lookup,
    create_daily_features,
    load_hourly_data,
    rolling_forecast,
    seasonal_naive_forecast,
)
from model_experiments import (  # noqa: E402
    add_christmas_calendar_features,
    attach_external_inputs,
    create_assumed_weather_table,
    external_weather_table_for_level,
    weather_features_for_level,
)
from run_pipeline import paired_daily_mae_interval  # noqa: E402

OUTPUTS = ROOT / "outputs"
ASSUMED_WEATHER_PATH = OUTPUTS / "assumed_weather_forecasts.csv"
EXPERIMENTS_PATH = OUTPUTS / "validation_experiments.csv"
FORECASTS_PATH = OUTPUTS / "validation_experiment_forecasts.csv"
SELECTION_PATH = OUTPUTS / "validation_experiment_selection.json"
WEATHER_TEST_PATH = OUTPUTS / "assumed_weather_test_report.csv"
MODEL_COMPARISON_PATH = OUTPUTS / "model_comparison.csv"
TRAINING_WINDOW_DAYS = 7
VALIDATION_START = pd.Timestamp("2012-11-06")
TEST_START = pd.Timestamp("2012-12-04")
PRODUCTION_SETTINGS = {
    "iterations": 900,
    "depth": 8,
    "learning_rate": 0.04,
    "l2_leaf_reg": 10,
}
SEED = 42


class PredictionAdapter:
    def __init__(self, model, features: list[str], transform: str = "identity"):
        self.model = model
        self.features = features
        self.transform = transform

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        prediction = np.asarray(
            self.model.predict(frame[self.features]),
            dtype=float,
        )
        if self.transform == "log1p":
            prediction = np.expm1(prediction)
        elif self.transform == "profile_ratio":
            prediction = prediction * frame["same_hour_mean_4w"].to_numpy(dtype=float)
        elif self.transform != "identity":
            raise ValueError(f"Unknown prediction transform: {self.transform}")
        return np.clip(prediction, 0, None)


def load_or_create_assumed_weather(raw: pd.DataFrame) -> pd.DataFrame:
    expected_hours = pd.date_range(
        pd.Timestamp(raw["datetime"].min()).floor("h"),
        pd.Timestamp(raw["datetime"].max()).ceil("h"),
        freq="h",
    )
    if ASSUMED_WEATHER_PATH.exists():
        existing = pd.read_csv(ASSUMED_WEATHER_PATH, parse_dates=["datetime"])
        if not pd.DatetimeIndex(existing["datetime"]).equals(expected_hours):
            raise ValueError(
                "The saved assumed-weather table does not cover the complete hourly "
                "source timeline; remove that specific generated artifact and rerun."
            )
        return existing
    table = create_assumed_weather_table(raw, seed=2025)
    table.to_csv(ASSUMED_WEATHER_PATH, index=False)
    return table


def fit_catboost(
    training: pd.DataFrame,
    features: list[str],
    *,
    loss: str = "RMSE",
    transform: str = "identity",
    seed: int = SEED,
    sample_weight: np.ndarray | None = None,
) -> PredictionAdapter:
    target = training["cnt"].to_numpy(dtype=float)
    if transform == "log1p":
        target = np.log1p(target)
    elif transform == "profile_ratio":
        target = target / np.maximum(
            training["same_hour_mean_4w"].to_numpy(dtype=float),
            1.0,
        )
    elif transform != "identity":
        raise ValueError(f"Unknown training transform: {transform}")

    model = CatBoostRegressor(
        **PRODUCTION_SETTINGS,
        loss_function=loss,
        verbose=False,
        task_type="CPU",
        thread_count=-1,
        random_seed=seed,
        allow_writing_files=False,
    )
    model.fit(training[features], target, sample_weight=sample_weight)
    return PredictionAdapter(model, features, transform)


def fit_lightgbm(
    training: pd.DataFrame,
    features: list[str],
) -> LGBMRegressor:
    model = LGBMRegressor(
        objective="regression",
        n_estimators=900,
        learning_rate=0.04,
        max_depth=8,
        num_leaves=31,
        reg_lambda=10.0,
        random_state=SEED,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        n_jobs=-1,
    )
    model.fit(training[features], training["cnt"].to_numpy(dtype=float))
    return model


def fit_holiday_catboost(training: pd.DataFrame) -> PredictionAdapter:
    features = [*FEATURES, "days_to_christmas", "christmas_window"]
    model = CatBoostRegressor(
        **PRODUCTION_SETTINGS,
        loss_function="RMSE",
        verbose=False,
        task_type="CPU",
        thread_count=-1,
        random_seed=SEED,
        allow_writing_files=False,
    )
    model.fit(training[features], training["cnt"].to_numpy(dtype=float))
    return PredictionAdapter(model, features)


def forecast_holiday_model(
    model: PredictionAdapter,
    raw: pd.DataFrame,
    calendar: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    history = raw.loc[raw["datetime"] < start, ["datetime", "cnt", "weathersit"]].copy()
    rows: list[pd.DataFrame] = []
    for target in pd.date_range(start, end, freq="D"):
        features = add_christmas_calendar_features(
            create_daily_features(history, target, calendar)
        )
        prediction = model.predict(features)
        actual = raw.set_index("datetime")["cnt"].reindex(features["datetime"]).to_numpy()
        day = features.copy()
        day["prediction"] = prediction
        day["cnt"] = actual
        day["actual_available"] = ~pd.isna(actual)
        day["forecast_date"] = target
        rows.append(day)
        revealed = pd.DataFrame(
            {
                "datetime": features["datetime"],
                "cnt": np.where(pd.isna(actual), prediction, actual),
                "weathersit": raw.set_index("datetime")["weathersit"].reindex(
                    features["datetime"]
                ).to_numpy(),
            }
        )
        history = pd.concat([history, revealed], ignore_index=True)
    return pd.concat(rows, ignore_index=True)


def rolling_refit_forecast(
    all_examples: pd.DataFrame,
    raw: pd.DataFrame,
    calendar: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    interval_days: int,
    add_holiday_features: bool = False,
) -> tuple[pd.DataFrame, float]:
    """Refit at the stated cadence, revealing each completed day only afterward."""

    started = time.perf_counter()
    first_date = pd.Timestamp(raw["datetime"].min()).normalize()
    first_example = first_date + pd.Timedelta(days=TRAINING_WINDOW_DAYS)
    history = raw.loc[
        raw["datetime"] < start, ["datetime", "cnt", "weathersit"]
    ].copy()
    rows: list[pd.DataFrame] = []
    predictor: PredictionAdapter | None = None
    holiday_features = [*FEATURES, "days_to_christmas", "christmas_window"]

    for index, target in enumerate(pd.date_range(start, end, freq="D")):
        if predictor is None or index % interval_days == 0:
            eligible = all_examples.loc[
                (pd.to_datetime(all_examples["datetime"]).dt.normalize() < target)
                & all_examples["cnt"].notna()
            ].copy()
            if add_holiday_features:
                eligible = add_christmas_calendar_features(eligible)
                predictor = fit_holiday_catboost(eligible)
            else:
                predictor = fit_catboost(eligible, FEATURES)

        features = create_daily_features(history, target, calendar)
        if add_holiday_features:
            features = add_christmas_calendar_features(features)
        prediction = predictor.predict(features)
        actual = raw.set_index("datetime")["cnt"].reindex(features["datetime"]).to_numpy()
        day = features.copy()
        day["prediction"] = prediction
        day["cnt"] = actual
        day["actual_available"] = ~pd.isna(actual)
        day["forecast_date"] = target
        rows.append(day)
        revealed = pd.DataFrame(
            {
                "datetime": features["datetime"],
                "cnt": np.where(pd.isna(actual), prediction, actual),
                "weathersit": raw.set_index("datetime")["weathersit"].reindex(
                    features["datetime"]
                ).to_numpy(),
            }
        )
        history = pd.concat([history, revealed], ignore_index=True)

    if predictor is None:
        raise ValueError(f"No forecast days between {start.date()} and {end.date()}.")
    return pd.concat(rows, ignore_index=True), time.perf_counter() - started


def forecast_external_weather(
    model,
    raw: pd.DataFrame,
    calendar: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    weather_table: pd.DataFrame,
    level: int,
) -> pd.DataFrame:
    external = external_weather_table_for_level(weather_table, level)
    features = [*FEATURES, *weather_features_for_level(level)]
    return rolling_forecast(
        model,
        raw,
        calendar,
        start,
        end,
        feature_columns=features,
        external_input_table=external,
    )


def external_weather_poisoning_test(
    model,
    raw: pd.DataFrame,
    calendar: pd.DataFrame,
    weather_table: pd.DataFrame,
    level: int,
    target: pd.Timestamp,
) -> dict[str, object]:
    """Keep the supplied forecast table fixed while poisoning all target-day facts."""

    original = forecast_external_weather(
        model, raw, calendar, target, target, weather_table, level
    )
    poisoned = raw.copy()
    future = poisoned["datetime"] >= target
    target_columns = [
        column
        for column in ("cnt", "weathersit", "temp", "hum", "windspeed")
        if column in poisoned
    ]
    poisoned.loc[future, target_columns] = 9_999_999
    after_poison = forecast_external_weather(
        model, poisoned, calendar, target, target, weather_table, level
    )
    unchanged = np.array_equal(
        original["prediction"].to_numpy(dtype=float),
        after_poison["prediction"].to_numpy(dtype=float),
    )
    return {
        "passed": bool(unchanged),
        "target_date": target.date().isoformat(),
        "weather_level": level,
        "external_weather_held_fixed": True,
        "poisoned_target_day_columns": target_columns,
    }


def _late_validation(frame: pd.DataFrame) -> pd.DataFrame:
    dates = pd.to_datetime(frame["datetime"]).dt.normalize()
    split = VALIDATION_START + pd.Timedelta(days=14)
    return frame.loc[dates >= split].copy()


def _record_result(
    name: str,
    forecast: pd.DataFrame,
    selected: pd.DataFrame,
    runtime: float,
    *,
    evaluation_window: str = "Full validation period",
    selection_eligible: bool = True,
    leakage_safe: bool = True,
    selected_period: pd.DataFrame | None = None,
    candidate_period: pd.DataFrame | None = None,
) -> dict[str, object]:
    candidate_eval = candidate_period if candidate_period is not None else forecast
    selected_eval = selected_period if selected_period is not None else selected
    metrics = forecast_metrics(candidate_eval)
    mean, low, high = paired_daily_mae_interval(candidate_eval, selected_eval)
    return {
        "Model": name,
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "WAPE (%)": metrics["WAPE"],
        "Rows": metrics["rows"],
        "Runtime (seconds)": runtime,
        "MAE difference vs CatBoost": mean,
        "Paired daily-MAE 95% low": low,
        "Paired daily-MAE 95% high": high,
        "Noise assessment": "Outside noise" if high < 0 else "Within noise",
        "Evaluation window": evaluation_window,
        "Selection eligible": selection_eligible,
        "Leakage safe": leakage_safe,
    }


def select_validation_candidate(results: pd.DataFrame) -> str:
    """Use only validation MAE, paired uncertainty, runtime, and leakage status."""

    required = {
        "Model",
        "MAE",
        "Runtime (seconds)",
        "Paired daily-MAE 95% high",
        "Selection eligible",
        "Leakage safe",
    }
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"Validation experiment table is missing: {sorted(missing)}")
    current = results.loc[results["Model"] == "CatBoost (production)"]
    if len(current) != 1:
        raise ValueError("Exactly one production CatBoost result is required.")
    base_mae = float(current.iloc[0]["MAE"])
    eligible = results.loc[
        results["Selection eligible"].astype(bool)
        & results["Leakage safe"].astype(bool)
        & (results["MAE"] < base_mae)
        & (results["Paired daily-MAE 95% high"] < 0)
    ]
    if eligible.empty:
        return "CatBoost (production)"
    return str(
        eligible.sort_values(["MAE", "Runtime (seconds)"], ascending=True)
        .iloc[0]["Model"]
    )


def run_validation_experiments() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    raw = load_hourly_data(ROOT)
    calendar = calendar_lookup(raw)
    last_date = raw["datetime"].max().normalize()
    validation_start = VALIDATION_START
    validation_end = TEST_START - pd.Timedelta(days=1)
    train_start = pd.Timestamp(raw["datetime"].min()).normalize() + pd.Timedelta(
        days=TRAINING_WINDOW_DAYS
    )
    validation_raw = raw.loc[
        raw["datetime"] < TEST_START
    ].copy()
    training_examples = build_examples(
        validation_raw,
        calendar,
        train_start,
        validation_start - pd.Timedelta(days=1),
    ).dropna(subset=["cnt"])
    all_validation_examples = build_examples(
        validation_raw,
        calendar,
        train_start,
        validation_end,
    )
    validation_training_examples = all_validation_examples.loc[
        pd.to_datetime(all_validation_examples["datetime"]).dt.normalize()
        < validation_start
    ].dropna(subset=["cnt"])

    weather_table = load_or_create_assumed_weather(raw)
    candidates: dict[str, pd.DataFrame] = {}
    runtimes: dict[str, float] = {}
    training = training_examples.copy()
    test_candidates = [
        ("CatBoost (production)", "RMSE", "identity", None),
        ("CatBoost MAE loss", "MAE", "identity", None),
        ("CatBoost Huber loss", "Huber:delta=20", "identity", None),
        ("CatBoost Poisson loss", "Poisson", "identity", None),
        ("CatBoost log1p target", "RMSE", "log1p", None),
        ("CatBoost profile ratio target", "RMSE", "profile_ratio", None),
    ]

    base_adapter: PredictionAdapter | None = None
    for name, loss, transform, weight in test_candidates:
        started = time.perf_counter()
        sample_weight = weight
        if name == "CatBoost recency-weighted":
            age_days = (
                validation_start
                - pd.to_datetime(training["datetime"]).dt.normalize()
            ).dt.days.to_numpy(dtype=float)
            sample_weight = np.exp(-np.log(2.0) * age_days / 365.0)
            name, loss, transform = "CatBoost recency-weighted", "RMSE", "identity"
        model = fit_catboost(
            training,
            FEATURES,
            loss=loss,
            transform=transform,
            sample_weight=sample_weight,
        )
        forecast = rolling_forecast(
            model,
            validation_raw,
            calendar,
            validation_start,
            validation_end,
        )
        candidates[name] = forecast
        runtimes[name] = time.perf_counter() - started
        if name == "CatBoost (production)":
            base_adapter = model

    if base_adapter is None:
        raise AssertionError("The production CatBoost control did not run.")

    age_days = (
        validation_start
        - pd.to_datetime(training["datetime"]).dt.normalize()
    ).dt.days.to_numpy(dtype=float)
    started = time.perf_counter()
    weighted_model = fit_catboost(
        training,
        FEATURES,
        sample_weight=np.exp(-np.log(2.0) * age_days / 365.0),
    )
    candidates["CatBoost recency-weighted"] = rolling_forecast(
        weighted_model,
        validation_raw,
        calendar,
        validation_start,
        validation_end,
    )
    runtimes["CatBoost recency-weighted"] = time.perf_counter() - started

    started = time.perf_counter()
    seed_predictions: list[pd.DataFrame] = []
    for seed in (42, 17, 2025):
        seed_model = fit_catboost(training, FEATURES, seed=seed)
        seed_predictions.append(
            rolling_forecast(
                seed_model,
                validation_raw,
                calendar,
                validation_start,
                validation_end,
            )
        )
    seed_average = seed_predictions[0].copy()
    seed_average["prediction"] = np.mean(
        [frame["prediction"].to_numpy(dtype=float) for frame in seed_predictions],
        axis=0,
    )
    candidates["CatBoost three-seed average"] = seed_average
    runtimes["CatBoost three-seed average"] = time.perf_counter() - started

    started = time.perf_counter()
    lightgbm = fit_lightgbm(training, FEATURES)
    candidates["LightGBM"] = rolling_forecast(
        lightgbm,
        validation_raw,
        calendar,
        validation_start,
        validation_end,
    )
    runtimes["LightGBM"] = time.perf_counter() - started

    started = time.perf_counter()
    ridge = Ridge(alpha=1.0)
    ridge.fit(training[FEATURES], training["cnt"].to_numpy(dtype=float))
    ridge_forecast = rolling_forecast(
        ridge,
        validation_raw,
        calendar,
        validation_start,
        validation_end,
    )
    candidates["Ridge"] = ridge_forecast
    runtimes["Ridge"] = time.perf_counter() - started

    base_values = candidates["CatBoost (production)"]["prediction"].to_numpy()
    lightgbm_values = candidates["LightGBM"]["prediction"].to_numpy()
    ridge_values = candidates["Ridge"]["prediction"].to_numpy()
    actual = candidates["CatBoost (production)"]["cnt"].to_numpy(dtype=float)
    validation_dates = pd.to_datetime(
        candidates["CatBoost (production)"]["datetime"]
    ).dt.normalize()
    blend_matrix = np.column_stack(
        [base_values, lightgbm_values, ridge_values]
    )
    calibration_rows = (
        (validation_dates < validation_start + pd.Timedelta(days=14))
        & np.isfinite(actual)
        & np.isfinite(blend_matrix).all(axis=1)
    )
    blend_weights, _ = nnls(
        blend_matrix[calibration_rows],
        actual[calibration_rows],
    )
    if blend_weights.sum() <= 0:
        blend_weights = np.ones(3, dtype=float)
    blend_weights = blend_weights / blend_weights.sum()
    blend = candidates["CatBoost (production)"].copy()
    blend["prediction"] = blend_matrix @ blend_weights
    candidates["CatBoost + LightGBM + Ridge blend"] = blend
    runtimes["CatBoost + LightGBM + Ridge blend"] = sum(
        runtimes[name] for name in ["CatBoost (production)", "LightGBM", "Ridge"]
    )

    holiday_training = add_christmas_calendar_features(training)
    started = time.perf_counter()
    holiday_model = fit_holiday_catboost(holiday_training)
    holiday_features = [*FEATURES, "days_to_christmas", "christmas_window"]
    holiday_validation = forecast_holiday_model(
        holiday_model,
        validation_raw,
        calendar,
        validation_start,
        validation_end,
    )
    candidates["CatBoost Christmas calendar"] = holiday_validation
    runtimes["CatBoost Christmas calendar"] = time.perf_counter() - started

    full_examples = all_validation_examples.dropna(subset=["cnt"])
    daily_refit, runtimes["CatBoost daily rolling refit"] = rolling_refit_forecast(
        full_examples,
        validation_raw,
        calendar,
        validation_start,
        validation_end,
        interval_days=1,
    )
    candidates["CatBoost daily rolling refit"] = daily_refit
    weekly_refit, runtimes["CatBoost weekly rolling refit"] = rolling_refit_forecast(
        full_examples,
        validation_raw,
        calendar,
        validation_start,
        validation_end,
        interval_days=7,
    )
    candidates["CatBoost weekly rolling refit"] = weekly_refit

    scenario_results: dict[str, pd.DataFrame] = {}
    scenario_poisoning: dict[str, dict[str, object]] = {}
    for level in (1, 2, 3):
        weather_columns = list(weather_features_for_level(level))
        external = external_weather_table_for_level(weather_table, level)
        augmented_training = attach_external_inputs(
            training,
            external,
            weather_columns,
        )
        augmented_features = [*FEATURES, *weather_columns]
        started = time.perf_counter()
        weather_model = fit_catboost(augmented_training, augmented_features)
        scenario_name = f"Assumed weather {level}x"
        forecast = forecast_external_weather(
            weather_model,
            validation_raw,
            calendar,
            validation_start,
            validation_end,
            weather_table,
            level,
        )
        scenario_results[scenario_name] = forecast
        candidates[scenario_name] = forecast
        runtimes[scenario_name] = time.perf_counter() - started
        poisoning = external_weather_poisoning_test(
            weather_model,
            validation_raw,
            calendar,
            weather_table,
            level,
            validation_start,
        )
        scenario_poisoning[scenario_name] = poisoning
        if not poisoning["passed"]:
            raise AssertionError(
                f"{scenario_name} changed when non-external future inputs were poisoned."
            )

    baseline = seasonal_naive_forecast(
        validation_raw,
        calendar,
        validation_start,
        validation_end,
    )
    candidates["Seasonal Profile"] = baseline
    runtimes["Seasonal Profile"] = 0.0
    base = candidates["CatBoost (production)"]
    records: list[dict[str, object]] = []
    for name, forecast in candidates.items():
        if name == "CatBoost (production)":
            records.append(
                _record_result(
                    name,
                    forecast,
                    base,
                    runtimes[name],
                    selection_eligible=True,
                )
            )
            continue
        if name == "CatBoost + LightGBM + Ridge blend":
            late_forecast = _late_validation(forecast)
            late_base = _late_validation(base)
            records.append(
                _record_result(
                    name,
                    forecast,
                    base,
                    runtimes[name],
                    evaluation_window="Last 14 validation days; blend weights fit on first 14",
                    selection_eligible=False,
                    candidate_period=late_forecast,
                    selected_period=late_base,
                )
            )
            continue
        records.append(
            _record_result(
                name,
                forecast,
                base,
                runtimes[name],
                selection_eligible=name != "Seasonal Profile",
            )
        )
    results = pd.DataFrame(records)

    # The Christmas feature is separately checked using only the 2011 holidays.
    holiday_end = pd.Timestamp("2011-12-31")
    raw_2011 = raw.loc[raw["datetime"] < pd.Timestamp("2012-01-01")].copy()
    holiday_calendar = calendar_lookup(raw_2011)
    holiday_examples = build_examples(
        raw_2011,
        holiday_calendar,
        train_start,
        holiday_end,
    ).dropna(subset=["cnt"])
    holiday_start = pd.Timestamp("2011-12-24")
    holiday_base, _ = rolling_refit_forecast(
        holiday_examples,
        raw_2011,
        holiday_calendar,
        holiday_start,
        holiday_end,
        interval_days=1,
    )
    holiday_feature_examples = add_christmas_calendar_features(holiday_examples)
    holiday_feature_model, holiday_feature_runtime = rolling_refit_forecast(
        holiday_feature_examples,
        raw_2011,
        holiday_calendar,
        holiday_start,
        holiday_end,
        interval_days=1,
        add_holiday_features=True,
    )
    holiday_mean, holiday_low, holiday_high = paired_daily_mae_interval(
        holiday_feature_model,
        holiday_base,
    )
    holiday_check = {
        "dates": int(pd.to_datetime(holiday_base["datetime"]).dt.normalize().nunique()),
        "base_mae": forecast_metrics(holiday_base)["MAE"],
        "calendar_mae": forecast_metrics(holiday_feature_model)["MAE"],
        "paired_daily_mae_difference": holiday_mean,
        "paired_daily_mae_95_low": holiday_low,
        "paired_daily_mae_95_high": holiday_high,
        "calendar_runtime_seconds": holiday_feature_runtime,
    }

    # Verify one validation forecast is invariant to poisoning future raw rows.
    from explanation_audit import future_poisoning_test

    poison = future_poisoning_test(validation_raw, validation_start)
    if not poison["passed"]:
        raise AssertionError(
            f"Future-poisoning check failed: {poison['changed_features']}"
        )

    chosen = select_validation_candidate(results)
    results["Chosen on validation"] = results["Model"].eq(chosen)
    results.to_csv(EXPERIMENTS_PATH, index=False)
    forecasts = pd.DataFrame(
        {
            "datetime": base["datetime"],
            "cnt": base["cnt"],
            **{
                name: frame["prediction"].to_numpy(dtype=float)
                for name, frame in candidates.items()
            },
        }
    )
    forecasts.to_csv(FORECASTS_PATH, index=False)
    selection = {
        "selection_rule": (
            "Adopt only a leakage-safe eligible candidate with lower full-validation "
            "MAE than production CatBoost and a paired daily-MAE 95% interval wholly "
            "below zero; ties and inconclusive results keep production CatBoost. "
            "Final-test scores are not read by this mode."
        ),
        "selected_model": chosen,
        "baseline_model": "CatBoost (production)",
        "validation_start": validation_start.isoformat(),
        "validation_end": validation_end.isoformat(),
        "paired_bootstrap_samples": 2000,
        "seed": SEED,
        "leakage_check": poison,
        "blend_weights_first_14_days": {
            "CatBoost": float(blend_weights[0]),
            "LightGBM": float(blend_weights[1]),
            "Ridge": float(blend_weights[2]),
        },
        "christmas_2011_backtest": holiday_check,
        "assumed_weather_validation": {
            name: forecast_metrics(frame)
            for name, frame in scenario_results.items()
        },
        "assumed_weather_future_poisoning": scenario_poisoning,
        "production_model_adopted": chosen != "CatBoost (production)",
    }
    SELECTION_PATH.write_text(
        json.dumps(selection, indent=2, default=str),
        encoding="utf-8",
    )
    return results, candidates


def run_assumed_weather_test_report() -> pd.DataFrame:
    if not SELECTION_PATH.exists():
        raise FileNotFoundError(
            "Run validation experiments and freeze selection before reporting test metrics."
        )
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    if not selection.get("selected_model"):
        raise ValueError("The validation selection artifact is incomplete.")

    raw = load_hourly_data(ROOT)
    calendar = calendar_lookup(raw)
    test_start = TEST_START
    end = pd.to_datetime(raw["datetime"]).max().normalize()
    train_start = pd.to_datetime(raw["datetime"]).min().normalize() + pd.Timedelta(
        days=TRAINING_WINDOW_DAYS
    )
    training = build_examples(
        raw,
        calendar,
        train_start,
        test_start - pd.Timedelta(days=1),
    ).dropna(subset=["cnt"])
    weather_table = load_or_create_assumed_weather(raw)
    test_end = pd.to_datetime(raw["datetime"]).max().normalize()
    lightgbm_started = time.perf_counter()
    lightgbm = fit_lightgbm(training, FEATURES)
    lightgbm_test = rolling_forecast(
        lightgbm,
        raw,
        calendar,
        test_start,
        test_end,
    )
    lightgbm_runtime = time.perf_counter() - lightgbm_started
    lightgbm_test.to_csv(OUTPUTS / "final_test_lightgbm.csv", index=False)
    catboost_test = forecast_metrics(
        pd.read_csv(OUTPUTS / "final_test_forecasts.csv")
    )
    oracle_test = forecast_metrics(
        pd.read_csv(OUTPUTS / "oracle_weather_test.csv")
    )
    oracle_gain = float(catboost_test["MAE"]) - float(oracle_test["MAE"])
    if oracle_gain <= 0:
        raise ValueError("The final-test oracle-weather error must exceed zero.")
    reports: list[dict[str, object]] = []
    for level in (1, 2, 3):
        started = time.perf_counter()
        weather_columns = list(weather_features_for_level(level))
        external = external_weather_table_for_level(weather_table, level)
        augmented_training = attach_external_inputs(
            training,
            external,
            weather_columns,
        )
        model = fit_catboost(
            augmented_training,
            [*FEATURES, *weather_columns],
        )
        forecast = forecast_external_weather(
            model,
            raw,
            calendar,
            test_start,
            end,
            weather_table,
            level,
        )
        metrics = forecast_metrics(forecast)
        reports.append(
            {
                "Scenario": f"Assumed weather {level}x",
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "WAPE (%)": metrics["WAPE"],
                "Observed rows": metrics["rows"],
                "28-day runtime (s)": time.perf_counter() - started,
                "Oracle gain retained (%)": (
                    (float(catboost_test["MAE"]) - float(metrics["MAE"]))
                    / oracle_gain
                    * 100
                ),
                "Status": (
                    "Report-only: assumes a weather forecast is available; "
                    "the source contains no real 2012 forecasts"
                ),
            }
        )
        forecast.to_csv(
            OUTPUTS / f"assumed_weather_{level}x_test_forecasts.csv",
            index=False,
        )
    result = pd.DataFrame(reports)
    result.to_csv(WEATHER_TEST_PATH, index=False)
    update_model_comparison(lightgbm_runtime)
    return result


def update_model_comparison(lightgbm_runtime: float) -> None:
    """Append report-only experiment rows without changing the frozen selection."""

    required_paths = [EXPERIMENTS_PATH, FORECASTS_PATH, MODEL_COMPARISON_PATH]
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot update comparison rows; missing artifacts: "
            + ", ".join(str(path.name) for path in missing)
        )
    experiments = pd.read_csv(EXPERIMENTS_PATH)
    weather_test = pd.read_csv(WEATHER_TEST_PATH)
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    comparison = pd.read_csv(MODEL_COMPARISON_PATH)
    scenario_names = [
        "LightGBM",
        "Assumed weather 1x",
        "Assumed weather 2x",
        "Assumed weather 3x",
    ]
    comparison = comparison.loc[
        ~comparison["Model"].isin(scenario_names)
    ].copy()

    rows: list[dict[str, object]] = []
    for model_name in scenario_names:
        validation = experiments.loc[experiments["Model"] == model_name]
        if len(validation) != 1:
            raise ValueError(f"Expected one validation row for {model_name}.")
        validation_row = validation.iloc[0]
        if model_name == "LightGBM":
            test_path = OUTPUTS / "final_test_lightgbm.csv"
            test = forecast_metrics(pd.read_csv(test_path))
            test_runtime = lightgbm_runtime
            uses_weather = False
            leakage_safe = True
            selectable = False
            status = "Usable comparison only; not offered in the forecast selector."
            settings = (
                "LightGBM, fixed seed 42, 900 trees; same 37 leak-free demand/calendar "
                "features as CatBoost."
            )
            reason = (
                "Not selected: validation MAE was "
                f"{float(validation_row['MAE']) - float(experiments.loc[experiments['Model'] == 'CatBoost (production)', 'MAE'].iloc[0]):.2f} "
                "higher than production CatBoost; final-test scores are report-only."
            )
        else:
            level = int(model_name.rsplit(" ", 1)[1][:-1])
            test_row = weather_test.loc[
                weather_test["Scenario"] == model_name
            ]
            if len(test_row) != 1:
                raise ValueError(f"Expected one final-test row for {model_name}.")
            test_row = test_row.iloc[0]
            test = {
                "MAE": float(test_row["MAE"]),
                "RMSE": float(test_row["RMSE"]),
                "WAPE": float(test_row["WAPE (%)"]),
                "rows": int(test_row["Observed rows"]),
            }
            test_runtime = float(test_row["28-day runtime (s)"])
            leakage_safe = bool(
                selection["assumed_weather_future_poisoning"][model_name]["passed"]
            )
            uses_weather = True
            selected = (
                selection["selected_model"] == "Assumed weather 2x"
                and level == 2
                and leakage_safe
            )
            selectable = selected
            status = (
                "Scenario only: assumes a weather forecast; this dataset contains "
                "no real 2012 forecasts."
            )
            settings = (
                f"CatBoost with the fixed-seed {level}x synthetic weather table; "
                "external forecast inputs held fixed in future-poisoning check."
            )
            reason = (
                f"Not selected: validation evidence was "
                f"{str(validation_row['Noise assessment']).lower()}; this scenario "
                "assumes weather forecasts that do not exist in the 2012 dataset. "
                "Final-test scores are report-only."
            )
        rows.append(
            {
                "Model": model_name,
                "Validation MAE": float(validation_row["MAE"]),
                "Validation RMSE": float(validation_row["RMSE"]),
                "Validation WAPE (%)": float(validation_row["WAPE (%)"]),
                "Test MAE": float(test["MAE"]),
                "Test RMSE": float(test["RMSE"]),
                "Test WAPE (%)": float(test["WAPE"]),
                "Observations": int(test["rows"]),
                "28-day runtime (s)": test_runtime,
                "Uses weather": uses_weather,
                "Leakage safe": leakage_safe,
                "Selectable": selectable,
                "Forecast-time status": status,
                "Selected": selection["selected_model"] == model_name,
                "Selection justification": reason,
                "Settings": settings,
                "Validation runtime (s)": float(
                    validation_row["Runtime (seconds)"]
                ),
            }
        )
    comparison = pd.concat(
        [comparison, pd.DataFrame(rows)],
        ignore_index=True,
    )
    selected_app_model = (
        "CatBoost"
        if selection["selected_model"] == "CatBoost (production)"
        else selection["selected_model"]
    )
    comparison["Selected"] = comparison["Model"].eq(selected_app_model)
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weather-test-report",
        action="store_true",
        help="After validation selection is frozen, report-only synthetic-weather test metrics.",
    )
    args = parser.parse_args()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    if args.weather_test_report:
        print(run_assumed_weather_test_report().to_string(index=False))
        return

    results, _ = run_validation_experiments()
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    print("VALIDATION-ONLY MODEL EXPERIMENTS")
    print(results.to_string(index=False))
    print(f"\nChosen on validation: {selection['selected_model']}")
    print(f"Christmas 2011 backtest: {selection['christmas_2011_backtest']}")
    print("Final-test scores were not read or used in this mode.")


if __name__ == "__main__":
    main()
