"""Rebuild leakage-safe validation and final test forecasts.

Run from the project root with:
    venv\\Scripts\\python.exe src\\run_pipeline.py

The final 28-day forecast is generated only after model selection on the
preceding validation window.  Test actuals are used only for reporting and
for revealing observed history to later rolling forecast days.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.linear_model import Ridge
from statsmodels.tsa.statespace.sarimax import SARIMAX

from forecasting import (
    FEATURES,
    FEATURE_NAMES,
    build_examples,
    calendar_lookup,
    load_hourly_data,
    rolling_forecast,
    seasonal_naive_forecast,
)
from evaluation import forecast_metrics


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"
MODELS = ROOT / "models"
PRODUCTION_TUNING = {
    "training_window": "full",
    "lag_feature_set": "all",
    "weather_input_mode": "none",
    "depth": 8,
    "iterations": 900,
}


def paired_daily_mae_interval(
    candidate: pd.DataFrame,
    selected: pd.DataFrame,
    *,
    seed: int = 42,
    bootstrap_samples: int = 2000,
) -> tuple[float, float, float]:
    """Bootstrap the candidate-minus-selected daily MAE difference on validation."""

    left = candidate.loc[:, ["datetime", "cnt", "prediction"]].rename(
        columns={"prediction": "candidate_prediction"}
    )
    right = selected.loc[:, ["datetime", "prediction"]].rename(
        columns={"prediction": "selected_prediction"}
    )
    paired = left.merge(right, on="datetime", validate="one_to_one")
    paired = paired.dropna(subset=["cnt"]).copy()
    paired["date"] = pd.to_datetime(paired["datetime"]).dt.normalize()
    paired["candidate_error"] = (
        paired["candidate_prediction"] - paired["cnt"]
    ).abs()
    paired["selected_error"] = (
        paired["selected_prediction"] - paired["cnt"]
    ).abs()
    daily = paired.groupby("date").agg(
        candidate_mae=("candidate_error", "mean"),
        selected_mae=("selected_error", "mean"),
    )
    differences = (
        daily["candidate_mae"] - daily["selected_mae"]
    ).to_numpy(dtype=float)
    if not len(differences):
        raise ValueError("Paired validation forecasts have no observed daily targets.")
    generator = np.random.default_rng(seed)
    samples = generator.choice(
        differences,
        size=(bootstrap_samples, len(differences)),
        replace=True,
    ).mean(axis=1)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return float(differences.mean()), float(lower), float(upper)


def train_model(
    train: pd.DataFrame,
    settings: dict,
    feature_columns: list[str] | None = None,
) -> CatBoostRegressor:
    model_features = feature_columns or FEATURES
    model = CatBoostRegressor(
        **settings,
        loss_function="RMSE",
        verbose=False,
        task_type="CPU",
        thread_count=-1,
        random_seed=42,
        allow_writing_files=False,
    )
    model.fit(train[model_features], train["cnt"])
    return model


def shap_outputs(
    model,
    data: pd.DataFrame,
    prediction_column: str,
    stem: str,
    feature_columns: list[str] | None = None,
) -> None:
    """Write CatBoost-native SHAP values and a global importance table."""

    model_features = feature_columns or FEATURES
    raw_prediction = np.asarray(model.predict(data[model_features]), dtype=float)
    shap_values = model.get_feature_importance(
        data=Pool(data[model_features]),
        type="ShapValues",
    )
    contributions = pd.DataFrame(
        shap_values[:, :-1],
        columns=[f"shap_{feature}" for feature in model_features],
    )
    contributions.insert(0, "datetime", data["datetime"].astype(str).to_numpy())
    contributions["actual"] = data["cnt"].to_numpy()
    contributions[prediction_column] = data[prediction_column].to_numpy()
    contributions["model_raw_prediction"] = raw_prediction
    contributions["base_value"] = shap_values[:, -1]
    contributions.to_csv(OUTPUTS / f"{stem}_shap_values.csv", index=False)

    importance = pd.DataFrame(
        {
            "feature": model_features,
            "feature_name": [FEATURE_NAMES[feature] for feature in model_features],
            "mean_absolute_shap": np.abs(shap_values[:, :-1]).mean(axis=0),
        }
    ).sort_values("mean_absolute_shap", ascending=False)
    importance.to_csv(OUTPUTS / f"{stem}_shap_feature_importance.csv", index=False)


def daily_report(
    forecast: pd.DataFrame,
    shap_path: Path,
    history: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> None:
    """Create operator summaries and model-specific peak explanations."""

    model_features = feature_columns or FEATURES
    forecast = forecast.copy()
    forecast["date"] = pd.to_datetime(forecast["datetime"]).dt.normalize()
    hist = history.copy()
    hist["date"] = hist["datetime"].dt.normalize()
    historical_daily = hist.groupby("date").agg(
        daily_demand=("cnt", "sum"),
        available_hours=("cnt", "count"),
        weekday=("datetime", lambda values: values.iloc[0].day_of_week),
    )
    typical = historical_daily.loc[historical_daily["available_hours"] == 24].groupby("weekday")["daily_demand"].mean()

    daily = forecast.groupby("date").agg(
        predicted_demand=("prediction", "sum"),
        actual_demand=("cnt", "sum"),
        available_hours=("cnt", "count"),
        weekday=("datetime", lambda values: pd.Timestamp(values.iloc[0]).day_of_week),
    ).reset_index()
    daily["coverage"] = daily["available_hours"] / 24 * 100
    daily["typical_weekday_demand"] = daily["weekday"].map(typical)
    daily["actual_demand"] = daily["actual_demand"].where(daily["available_hours"] == 24)
    daily["forecast_difference_pct"] = (
        (daily["predicted_demand"] - daily["typical_weekday_demand"])
        / daily["typical_weekday_demand"].replace(0, np.nan)
        * 100
    )

    def recommendation(row: pd.Series) -> str:
        delta = row["forecast_difference_pct"]
        if pd.isna(delta):
            return "No complete historical weekday comparison is available."
        if delta >= 20:
            return "Prepare additional capacity: forecast is at least 20% above the typical weekday level."
        if delta <= -20:
            return "Use a lower-demand operating plan: forecast is at least 20% below the typical weekday level."
        return "Plan near the normal weekday operating level."

    daily["recommendation"] = daily.apply(recommendation, axis=1)
    daily["status"] = np.where(daily["available_hours"] == 24, "Complete actual day", "Partial actual data")
    daily["model"] = "CatBoost regression"
    daily["explanation_method"] = "SHAP attribution of CatBoost features"
    daily.to_csv(OUTPUTS / "daily_operator_summary.csv", index=False)

    shap_df = pd.read_csv(shap_path)
    shap_df["datetime"] = pd.to_datetime(shap_df["datetime"])
    peaks: list[dict] = []
    for date, group in forecast.groupby("date"):
        for _, row in group.nlargest(3, "prediction").iterrows():
            match = shap_df.loc[shap_df["datetime"] == row["datetime"]]
            if match.empty:
                continue
            shap_row = match.iloc[0]
            items = sorted(
                [
                    {
                        "feature": feature,
                        "reason": FEATURE_NAMES[feature],
                        "contribution": float(shap_row[f"shap_{feature}"]),
                    }
                    for feature in model_features
                ],
                key=lambda item: abs(item["contribution"]),
                reverse=True,
            )[:3]
            reasons = [
                f"{item['reason']} {'increased' if item['contribution'] >= 0 else 'decreased'} the CatBoost prediction by {abs(item['contribution']):.1f} bikes"
                for item in items
            ]
            peaks.append(
                {
                    "date": date.date().isoformat(),
                    "peak_hour": row["datetime"].strftime("%H:%M"),
                    "predicted_demand": round(float(row["prediction"]), 2),
                    "reason_1": reasons[0],
                    "reason_2": reasons[1],
                    "reason_3": reasons[2],
                    "explanation_method": "CatBoost SHAP attribution; not causal",
                }
            )
    pd.DataFrame(peaks).to_csv(OUTPUTS / "daily_peak_explanations.csv", index=False)


def run_sarimax_rolling(
    raw: pd.DataFrame,
    fit_end: pd.Timestamp,
    forecast_start: pd.Timestamp,
    forecast_end: pd.Timestamp,
) -> tuple[pd.DataFrame, float]:
    """Fit a weekly-Fourier/calendar SARIMAX and forecast day by day."""

    started = time.perf_counter()
    hourly = raw.set_index("datetime")["cnt"].asfreq("h")
    calendar = calendar_lookup(raw)
    train_series = hourly.loc[hourly.index < fit_end]
    train_exog = sarimax_exogenous_features(train_series.index, calendar)
    fitted = SARIMAX(
        train_series,
        exog=train_exog,
        order=(0, 0, 0),
        seasonal_order=(0, 0, 0, 0),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=100)

    rows: list[pd.DataFrame] = []
    for target_date in pd.date_range(forecast_start, forecast_end, freq="D"):
        timestamps = pd.date_range(target_date, periods=24, freq="h")
        exog = sarimax_exogenous_features(timestamps, calendar)
        predictions = np.clip(
            fitted.get_forecast(steps=24, exog=exog).predicted_mean.to_numpy(),
            0,
            None,
        )
        actual = hourly.reindex(timestamps).to_numpy()
        rows.append(pd.DataFrame({"datetime": timestamps, "prediction": predictions, "cnt": actual}))
        fitted = fitted.append(
            pd.Series(actual, index=timestamps, name=train_series.name),
            exog=exog,
            refit=False,
        )

    result = pd.concat(rows, ignore_index=True)
    result["actual_available"] = result["cnt"].notna()
    return result, time.perf_counter() - started


def sarimax_exogenous_features(
    timestamps: pd.DatetimeIndex,
    calendar: pd.DataFrame,
) -> pd.DataFrame:
    """Build known-ahead weekly Fourier and calendar regressors."""

    index = pd.DatetimeIndex(timestamps)
    weekly_hour = index.day_of_week * 24 + index.hour
    features = pd.DataFrame(index=index)
    for order in range(1, 4):
        daily_angle = 2 * np.pi * order * index.hour / 24
        features[f"daily_sin_{order}"] = np.sin(daily_angle)
        features[f"daily_cos_{order}"] = np.cos(daily_angle)
    for order in range(1, 4):
        angle = 2 * np.pi * order * weekly_hour / 168
        features[f"weekly_sin_{order}"] = np.sin(angle)
        features[f"weekly_cos_{order}"] = np.cos(angle)

    calendar_dates = index.normalize()
    known_calendar = calendar.reindex(calendar_dates)
    features["holiday"] = known_calendar["holiday"].fillna(0).to_numpy()
    workingday = known_calendar["workingday"].to_numpy(dtype=float)
    workingday = np.where(np.isnan(workingday), index.day_of_week < 5, workingday)
    features["workingday"] = workingday
    for season in (2, 3, 4):
        features[f"season_{season}"] = (
            known_calendar["season"].to_numpy() == season
        ).astype(int)
    return features.astype(float)


def last_week_same_hour_forecast(
    raw: pd.DataFrame,
    calendar: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Forecast each hour from the latest observed same hour one week earlier."""

    class SameHourLastWeek:
        def predict(self, features: pd.DataFrame) -> np.ndarray:
            return features["lag_168"].to_numpy()

    return rolling_forecast(SameHourLastWeek(), raw, calendar, start_date, end_date)


def main() -> None:
    for directory in (PROCESSED, OUTPUTS, MODELS):
        directory.mkdir(parents=True, exist_ok=True)

    raw = load_hourly_data(ROOT)
    calendar = calendar_lookup(raw)
    last_date = raw["datetime"].max().normalize()
    test_start = last_date - pd.Timedelta(days=27)
    validation_start = test_start - pd.Timedelta(days=28)
    validation_end = test_start - pd.Timedelta(days=1)
    train_start = raw["datetime"].min().normalize() + pd.Timedelta(days=7)

    print(f"Train: {train_start.date()} to {(validation_start - pd.Timedelta(days=1)).date()}")
    print(f"Validation: {validation_start.date()} to {(test_start - pd.Timedelta(days=1)).date()}")
    print(f"Test: {test_start.date()} to {last_date.date()}")

    train = build_examples(raw, calendar, train_start, validation_start - pd.Timedelta(days=1))
    validation = build_examples(raw, calendar, validation_start, test_start - pd.Timedelta(days=1))
    train_observed = train.dropna(subset=["cnt"]).copy()
    validation_observed = validation.dropna(subset=["cnt"]).copy()

    # These are the persisted inputs used by the dashboard and audits.
    raw.loc[raw["datetime"] < validation_start].to_csv(PROCESSED / "train.csv", index=False)
    raw.loc[(raw["datetime"] >= validation_start) & (raw["datetime"] < test_start)].to_csv(PROCESSED / "validation.csv", index=False)
    raw.loc[raw["datetime"] >= test_start].to_csv(PROCESSED / "test.csv", index=False)
    train.to_csv(PROCESSED / "train_features.csv", index=False)
    validation.to_csv(PROCESSED / "validation_features.csv", index=False)

    base_settings = {
        "iterations": PRODUCTION_TUNING["iterations"],
        "depth": PRODUCTION_TUNING["depth"],
        "learning_rate": 0.04,
        "l2_leaf_reg": 10,
    }
    lag_feature_removals = {
        "all": set(),
        "compact": {"lag_48", "lag_72", "lag_336", "lag_504"},
        "recent": {
            "lag_168",
            "lag_336",
            "lag_504",
            "same_weekday_hour_mean_4w",
            "same_weekday_hour_mean_8w",
        },
        "weekly_profile": {
            "lag_24",
            "lag_48",
            "lag_72",
            "mean_24h",
            "median_7d",
            "trend_24h_vs_7d",
            "recent_level_change",
        },
    }
    weather_mode_features = {
        "none": [],
        "last observed": ["latest_observed_weather"],
        "trailing": [
            "prior_week_weather_mode",
            "prior_week_weather_frequency",
        ],
        "climatology": [
            "climatology_weather_mode",
            "climatology_weather_frequency",
        ],
    }
    tuning_levels = [
        ("Training window", "Full history", "full", "all", "none", 8, 900),
        ("Training window", "Last 365 days", "365 days", "all", "none", 8, 900),
        ("Training window", "Last 180 days", "180 days", "all", "none", 8, 900),
        ("Training window", "Last 90 days", "90 days", "all", "none", 8, 900),
        ("Lag feature set", "All lags", "full", "all", "none", 8, 900),
        ("Lag feature set", "Compact lags", "full", "compact", "none", 8, 900),
        ("Lag feature set", "Recent-demand lags", "full", "recent", "none", 8, 900),
        ("Lag feature set", "Weekly-profile lags", "full", "weekly_profile", "none", 8, 900),
        ("Weather input mode", "No weather", "full", "all", "none", 8, 900),
        ("Weather input mode", "Last observed", "full", "all", "last observed", 8, 900),
        ("Weather input mode", "Trailing week", "full", "all", "trailing", 8, 900),
        ("Weather input mode", "Past climatology", "full", "all", "climatology", 8, 900),
        ("CatBoost depth", "4", "full", "all", "none", 4, 900),
        ("CatBoost depth", "6", "full", "all", "none", 6, 900),
        ("CatBoost depth", "8", "full", "all", "none", 8, 900),
        ("CatBoost iterations", "600", "full", "all", "none", 8, 600),
        ("CatBoost iterations", "900", "full", "all", "none", 8, 900),
        ("CatBoost iterations", "1200", "full", "all", "none", 8, 1200),
    ]
    trial_cache: dict[tuple[str, str, str, int, int], dict[str, object]] = {}

    def run_validation_trial(
        window: str,
        lag_set: str,
        weather_mode: str,
        depth: int,
        iterations: int,
    ) -> dict[str, object]:
        key = (window, lag_set, weather_mode, depth, iterations)
        if key in trial_cache:
            return trial_cache[key]

        model_features = [
            feature
            for feature in FEATURES
            if feature not in lag_feature_removals[lag_set]
        ]
        model_features.extend(weather_mode_features[weather_mode])
        train_rows = train_observed
        if window != "full":
            start = validation_start - pd.Timedelta(days=int(window.split()[0]))
            train_rows = train_rows.loc[train_rows["datetime"] >= start]

        settings = {**base_settings, "depth": depth, "iterations": iterations}
        started = time.perf_counter()
        model = train_model(train_rows, settings, model_features)
        forecast = rolling_forecast(
            model,
            raw,
            calendar,
            validation_start,
            validation_end,
            feature_columns=model_features,
        )
        metrics = forecast_metrics(forecast)
        trial_cache[key] = {
            "candidate": len(trial_cache) + 1,
            "settings": settings,
            "feature_columns": model_features,
            "forecast": forecast,
            "metrics": metrics,
            "runtime_seconds": time.perf_counter() - started,
        }
        return trial_cache[key]

    tuning_rows: list[dict[str, object]] = []
    for factor, level, window, lag_set, weather_mode, depth, iterations in tuning_levels:
        trial = run_validation_trial(window, lag_set, weather_mode, depth, iterations)
        metrics = trial["metrics"]
        tuning_rows.append(
            {
                "candidate": trial["candidate"],
                "factor": factor,
                "level": level,
                "training_window": window,
                "lag_feature_set": lag_set,
                "weather_input_mode": weather_mode,
                "depth": depth,
                "iterations": iterations,
                "learning_rate": base_settings["learning_rate"],
                "l2_leaf_reg": base_settings["l2_leaf_reg"],
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "WAPE (%)": metrics["WAPE"],
                "training_seconds": trial["runtime_seconds"],
            }
        )

    tuning = pd.DataFrame(tuning_rows)
    selected_key = (
        PRODUCTION_TUNING["training_window"],
        PRODUCTION_TUNING["lag_feature_set"],
        PRODUCTION_TUNING["weather_input_mode"],
        PRODUCTION_TUNING["depth"],
        PRODUCTION_TUNING["iterations"],
    )
    selected_trial = trial_cache[selected_key]
    selected_by_factor = {
        "Training window": selected_key[0],
        "Lag feature set": selected_key[1],
        "Weather input mode": selected_key[2],
        "CatBoost depth": selected_key[3],
        "CatBoost iterations": selected_key[4],
    }
    tuning["Selected"] = [
        (
            row["factor"] in {"Training window", "Lag feature set", "Weather input mode"}
            and row[
                {
                    "Training window": "training_window",
                    "Lag feature set": "lag_feature_set",
                    "Weather input mode": "weather_input_mode",
                }[row["factor"]]
            ] == selected_by_factor[row["factor"]]
        )
        or (
            row["factor"] == "CatBoost depth"
            and int(row["depth"]) == int(selected_by_factor["CatBoost depth"])
        )
        or (
            row["factor"] == "CatBoost iterations"
            and int(row["iterations"]) == int(selected_by_factor["CatBoost iterations"])
        )
        for _, row in tuning.iterrows()
    ]
    noise_rows = [
        paired_daily_mae_interval(
            trial_cache[
                (
                    row["training_window"],
                    row["lag_feature_set"],
                    row["weather_input_mode"],
                    int(row["depth"]),
                    int(row["iterations"]),
                )
            ]["forecast"],
            selected_trial["forecast"],
        )
        for _, row in tuning.iterrows()
    ]
    tuning["MAE difference vs selected"] = [
        float(row["MAE"]) - float(selected_trial["metrics"]["MAE"])
        for _, row in tuning.iterrows()
    ]
    tuning["Paired daily-MAE 95% low"] = [interval[1] for interval in noise_rows]
    tuning["Paired daily-MAE 95% high"] = [interval[2] for interval in noise_rows]
    tuning["Noise assessment"] = [
        "Within noise"
        if interval[1] <= 0 <= interval[2]
        else "Outside noise"
        for interval in noise_rows
    ]
    tuning.to_csv(OUTPUTS / "tuning_results.csv", index=False)
    selected_settings = dict(selected_trial["settings"])
    selected_feature_columns = list(selected_trial["feature_columns"])
    selected_training_window, selected_lag_set, selected_weather_mode, _, _ = selected_key
    validation_forecast = selected_trial["forecast"].copy()
    validation_forecast.to_csv(OUTPUTS / "catboost_validation.csv", index=False)
    print(
        f"Preserved production validation trial: {selected_key}; "
        f"MAE={selected_trial['metrics']['MAE']:.2f}, "
        f"runtime={selected_trial['runtime_seconds']:.2f}s"
    )

    started = time.perf_counter()
    baseline_forecast = seasonal_naive_forecast(raw, calendar, validation_start, validation_end)
    baseline_validation_runtime = time.perf_counter() - started
    baseline_forecast.to_csv(OUTPUTS / "baseline_validation.csv", index=False)

    started = time.perf_counter()
    final_baseline = seasonal_naive_forecast(raw, calendar, test_start, last_date)
    baseline_test_runtime = time.perf_counter() - started
    final_baseline.to_csv(OUTPUTS / "final_test_baseline.csv", index=False)

    started = time.perf_counter()
    last_week_validation = last_week_same_hour_forecast(
        raw,
        calendar,
        validation_start,
        validation_end,
    )
    last_week_validation_runtime = time.perf_counter() - started
    last_week_validation.to_csv(OUTPUTS / "last_week_validation.csv", index=False)

    started = time.perf_counter()
    ridge_validation_model = Ridge(alpha=1.0)
    ridge_validation_model.fit(train_observed[FEATURES], train_observed["cnt"])
    ridge_validation = rolling_forecast(
        ridge_validation_model,
        raw,
        calendar,
        validation_start,
        validation_end,
    )
    ridge_validation_runtime = time.perf_counter() - started
    ridge_validation.to_csv(OUTPUTS / "ridge_validation.csv", index=False)

    reference_start = validation_start - pd.Timedelta(days=56)
    sarimax_reference, _ = run_sarimax_rolling(
        raw,
        reference_start,
        reference_start,
        validation_start - pd.Timedelta(days=1),
    )
    sarimax_reference.to_csv(OUTPUTS / "sarimax_reference_history.csv", index=False)

    sarimax_forecast, sarimax_runtime = run_sarimax_rolling(
        raw, validation_start, validation_start, test_start - pd.Timedelta(days=1)
    )
    sarimax_forecast.to_csv(OUTPUTS / "sarimax_validation.csv", index=False)

    final_sarimax, final_sarimax_runtime = run_sarimax_rolling(
        raw, test_start, test_start, last_date
    )
    final_sarimax.to_csv(OUTPUTS / "final_test_sarimax.csv", index=False)

    # The final model uses only labels available before the test period.
    final_training = pd.concat([train_observed, validation_observed], ignore_index=True)
    if selected_training_window == "365 days":
        final_training = final_training.loc[
            final_training["datetime"] >= test_start - pd.Timedelta(days=365)
        ]
    weather_targets = raw.loc[:, ["datetime", "weathersit"]]
    oracle_feature_columns = [*selected_feature_columns, "weathersit"]
    oracle_validation_training = train_observed.merge(
        weather_targets,
        on="datetime",
        how="left",
        validate="one_to_one",
    )
    started = time.perf_counter()
    oracle_validation_model = train_model(
        oracle_validation_training,
        selected_settings,
        oracle_feature_columns,
    )
    oracle_validation = rolling_forecast(
        oracle_validation_model,
        raw,
        calendar,
        validation_start,
        validation_end,
        feature_columns=oracle_feature_columns,
        oracle_weather=True,
    )
    oracle_validation_runtime = time.perf_counter() - started
    oracle_validation.to_csv(OUTPUTS / "oracle_weather_validation.csv", index=False)

    oracle_final_training = final_training.merge(
        weather_targets,
        on="datetime",
        how="left",
        validate="one_to_one",
    )
    started = time.perf_counter()
    final_model = train_model(
        final_training,
        selected_settings,
        selected_feature_columns,
    )
    test_forecast = rolling_forecast(
        final_model,
        raw,
        calendar,
        test_start,
        last_date,
        feature_columns=selected_feature_columns,
    )
    catboost_test_runtime = time.perf_counter() - started
    final_model.save_model(MODELS / "catboost_model.cbm")
    test_forecast.to_csv(OUTPUTS / "final_test_forecasts.csv", index=False)
    test_forecast[["datetime", "prediction", "cnt", "actual_available", "forecast_date"]].to_csv(
        OUTPUTS / "final_test_forecasts_compact.csv", index=False
    )

    started = time.perf_counter()
    oracle_test_model = train_model(
        oracle_final_training,
        selected_settings,
        oracle_feature_columns,
    )
    oracle_test = rolling_forecast(
        oracle_test_model,
        raw,
        calendar,
        test_start,
        last_date,
        feature_columns=oracle_feature_columns,
        oracle_weather=True,
    )
    oracle_test_runtime = time.perf_counter() - started
    oracle_test.to_csv(OUTPUTS / "oracle_weather_test.csv", index=False)

    started = time.perf_counter()
    last_week_test = last_week_same_hour_forecast(raw, calendar, test_start, last_date)
    last_week_test_runtime = time.perf_counter() - started
    last_week_test.to_csv(OUTPUTS / "final_test_last_week.csv", index=False)

    started = time.perf_counter()
    final_ridge_model = Ridge(alpha=1.0)
    final_ridge_model.fit(final_training[FEATURES], final_training["cnt"])
    ridge_test = rolling_forecast(final_ridge_model, raw, calendar, test_start, last_date)
    ridge_test_runtime = time.perf_counter() - started
    ridge_test.to_csv(OUTPUTS / "final_test_ridge.csv", index=False)

    comparison_frames = [
        {
            "Model": "CatBoost",
            "validation": validation_forecast,
            "test": test_forecast,
            "validation_runtime": float(selected_trial["runtime_seconds"]),
            "test_runtime": catboost_test_runtime,
            "tuning_summary": (
                f"depth={selected_settings['depth']}, iterations={selected_settings['iterations']}, "
                f"window={selected_training_window}, lags={selected_lag_set}, "
                f"weather={selected_weather_mode}"
            ),
            "uses_weather": selected_weather_mode == "past-only",
            "simplicity": "Nonlinear boosted trees on historical-demand and calendar inputs.",
        },
        {
            "Model": "Seasonal Profile",
            "validation": baseline_forecast,
            "test": final_baseline,
            "validation_runtime": baseline_validation_runtime,
            "test_runtime": baseline_test_runtime,
            "tuning_summary": "Mean of the same hour over the previous four weeks.",
            "uses_weather": False,
            "simplicity": "Simple, transparent four-week same-hour average.",
        },
        {
            "Model": "Same hour last week",
            "validation": last_week_validation,
            "test": last_week_test,
            "validation_runtime": last_week_validation_runtime,
            "test_runtime": last_week_test_runtime,
            "tuning_summary": "Latest observed count at the same hour one week earlier.",
            "uses_weather": False,
            "simplicity": "No fitted parameters; a single historical lag.",
        },
        {
            "Model": "Ridge",
            "validation": ridge_validation,
            "test": ridge_test,
            "validation_runtime": ridge_validation_runtime,
            "test_runtime": ridge_test_runtime,
            "tuning_summary": f"Ridge regression, alpha=1.0, using the same {len(FEATURES)} features.",
            "uses_weather": False,
            "simplicity": "Linear model on the same features as CatBoost.",
        },
        {
            "Model": "SARIMAX",
            "validation": sarimax_forecast,
            "test": final_sarimax,
            "validation_runtime": sarimax_runtime,
            "test_runtime": final_sarimax_runtime,
            "tuning_summary": "Daily and weekly Fourier terms plus holiday, working-day and season regressors.",
            "uses_weather": False,
            "simplicity": "Harmonic regression with known-ahead calendar terms; no fitted lag dynamics.",
        },
        {
            "Model": "Oracle weather",
            "validation": oracle_validation,
            "test": oracle_test,
            "validation_runtime": oracle_validation_runtime,
            "test_runtime": oracle_test_runtime,
            "tuning_summary": (
                "CatBoost with target-day observed weather; diagnostic oracle only."
            ),
            "uses_weather": True,
            "leakage_safe": False,
            "selectable": False,
            "forecast_time_status": "Not usable: uses future weather",
            "simplicity": "Uses observed target-day weather unavailable at forecast time.",
        },
    ]
    for row in comparison_frames:
        row.setdefault("leakage_safe", True)
        row.setdefault(
            "selectable",
            row["Model"] in {"CatBoost", "Seasonal Profile", "SARIMAX"},
        )
        row.setdefault("forecast_time_status", "Usable")
    for row in comparison_frames:
        row["validation_metrics"] = forecast_metrics(row["validation"])
        row["test_metrics"] = forecast_metrics(row["test"])
    selected_comparison = min(
        [row for row in comparison_frames if row["leakage_safe"]],
        key=lambda row: (
            row["validation_metrics"]["MAE"],
            row["validation_runtime"],
        ),
    )
    selected_model_name = str(selected_comparison["Model"])
    selected_validation_mae = float(selected_comparison["validation_metrics"]["MAE"])
    comparison_rows = []
    for row in comparison_frames:
        validation_metrics = row["validation_metrics"]
        test_metrics = row["test_metrics"]
        is_selected = row["Model"] == selected_model_name
        if not row["leakage_safe"]:
            weather_note = "Not usable: uses future weather."
        elif row["uses_weather"]:
            weather_note = "Past-observed weather only; target-day weather is unknown."
        else:
            weather_note = "Weather is not used."
        if not row["leakage_safe"]:
            justification = (
                "Not usable: uses future weather. This oracle row is diagnostic only; "
                "it is excluded from selection and cannot be selected in the forecast view."
            )
        elif is_selected:
            justification = (
                f"Selected using validation MAE ({selected_validation_mae:.2f}); "
                f"28-day fit/forecast runtime was {row['test_runtime']:.2f}s. "
                f"{row['simplicity']} {weather_note} Test metrics are reported "
                "for evaluation only and did not determine selection."
            )
        else:
            gap = float(validation_metrics["MAE"]) - selected_validation_mae
            justification = (
                f"Not selected: validation MAE was {gap:.2f} higher than "
                f"{selected_model_name}; 28-day fit/forecast runtime was "
                f"{row['test_runtime']:.2f}s. {row['simplicity']} {weather_note}"
            )
        comparison_rows.append(
            {
                "Model": row["Model"],
                "Validation MAE": validation_metrics["MAE"],
                "Validation RMSE": validation_metrics["RMSE"],
                "Validation WAPE (%)": validation_metrics["WAPE"],
                "Test MAE": test_metrics["MAE"],
                "Test RMSE": test_metrics["RMSE"],
                "Test WAPE (%)": test_metrics["WAPE"],
                "Observations": test_metrics["rows"],
                "28-day runtime (s)": row["test_runtime"],
                "Uses weather": row["uses_weather"],
                "Leakage safe": row["leakage_safe"],
                "Selectable": row["selectable"],
                "Forecast-time status": row["forecast_time_status"],
                "Selected": is_selected,
                "Selection justification": justification,
                "Settings": row["tuning_summary"],
                "Validation runtime (s)": row["validation_runtime"],
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(OUTPUTS / "model_comparison.csv", index=False)
    catboost_metrics = forecast_metrics(validation_forecast)
    baseline_metrics = forecast_metrics(baseline_forecast)

    # Validation explanations are generated by the selected validation model.
    validation_training = train_observed
    if selected_training_window == "365 days":
        validation_training = validation_training.loc[
            validation_training["datetime"]
            >= validation_start - pd.Timedelta(days=365)
        ]
    validation_model = train_model(
        validation_training,
        selected_settings,
        selected_feature_columns,
    )
    validation_model.save_model(MODELS / "catboost_validation.cbm")
    validation_for_shap = validation_forecast.copy()
    validation_for_shap["cnt"] = validation_forecast["cnt"]
    validation_for_shap["prediction"] = validation_forecast["prediction"]
    shap_outputs(
        validation_model,
        validation_for_shap,
        "prediction",
        "catboost",
        selected_feature_columns,
    )

    # Test explanations are the operator-facing explanations for the deployed model.
    test_for_shap = test_forecast.copy()
    shap_outputs(
        final_model,
        test_for_shap,
        "prediction",
        "final_test",
        selected_feature_columns,
    )
    daily_report(
        test_forecast,
        OUTPUTS / "final_test_shap_values.csv",
        raw.loc[raw["datetime"] < test_start].copy(),
        selected_feature_columns,
    )

    # Explanation validation: perturb one cited, forecast-time feature and
    # verify that the model responds in the direction shown to operators.
    check_rows = validation.dropna(subset=["cnt"]).head(24).copy()
    original = final_model.predict(check_rows[selected_feature_columns])
    perturbed = check_rows[selected_feature_columns].copy()
    perturbed["lag_24"] = perturbed["lag_24"] + 50
    counterfactual = final_model.predict(perturbed)
    explanation_check = pd.DataFrame(
        {
            "datetime": check_rows["datetime"].to_numpy(),
            "original_lag_24": check_rows["lag_24"].to_numpy(),
            "counterfactual_lag_24": perturbed["lag_24"].to_numpy(),
            "original_prediction": original,
            "counterfactual_prediction": counterfactual,
        }
    )
    explanation_check["prediction_change"] = explanation_check["counterfactual_prediction"] - explanation_check["original_prediction"]
    explanation_check.to_csv(OUTPUTS / "counterfactual_results.csv", index=False)

    metadata = {
        "last_observed_timestamp": raw["datetime"].max().isoformat(),
        "validation_start": validation_start.isoformat(),
        "validation_end": (test_start - pd.Timedelta(hours=1)).isoformat(),
        "test_start": test_start.isoformat(),
        "test_end": last_date + pd.Timedelta(hours=23),
        "test_forecast_rows": int(len(test_forecast)),
        "test_actual_rows": int(test_forecast["actual_available"].sum()),
        "selected_settings": selected_settings,
        "selected_model": selected_model_name,
        "selected_training_window": selected_training_window,
        "selected_lag_feature_set": selected_lag_set,
        "selected_weather_input_mode": selected_weather_mode,
        "selected_feature_columns": selected_feature_columns,
        "tuning_selection_metric": "Production settings are preserved; expanded one-factor validation trials are diagnostics only",
        "tuning_noise_method": "Paired bootstrap of 28 validation daily-MAE differences; 95% interval includes zero means within noise",
        "oracle_weather_status": "Not usable: uses future weather; excluded from selection and forecast selector",
        "validation_model": str(MODELS / "catboost_validation.cbm"),
        "validation_metrics": {"CatBoost": catboost_metrics, "Seasonal Profile": baseline_metrics},
        "model_selector": ["CatBoost", "Seasonal Profile", "SARIMAX"],
        "final_sarimax_runtime_seconds": round(final_sarimax_runtime, 2),
        "explanation_method": "CatBoost SHAP attribution of the unclipped model output; operational forecasts are clipped at zero",
    }
    (OUTPUTS / "pipeline_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    print("\nSelected settings:", selected_settings)
    print("Validation comparison:")
    print(comparison.to_string(index=False))
    print(f"Final test rows: {len(test_forecast)} (expected 28 x 24 = 672)")


if __name__ == "__main__":
    main()
