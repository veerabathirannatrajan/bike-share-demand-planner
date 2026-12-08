"""Verify the checked-in forecasting protocol and generated submission artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from explanation_audit import future_poisoning_test
from evaluation import forecast_metrics
from forecasting import FEATURES, WEATHER_FEATURES, load_hourly_data
from reliability import validation_band_report, validation_error_evidence


EXPECTED = {
    "training_start": pd.Timestamp("2011-01-01 00:00:00"),
    "training_end": pd.Timestamp("2012-11-05 23:00:00"),
    "validation_start": pd.Timestamp("2012-11-06 00:00:00"),
    "validation_end": pd.Timestamp("2012-12-03 23:00:00"),
    "test_start": pd.Timestamp("2012-12-04 00:00:00"),
    "test_end": pd.Timestamp("2012-12-31 23:00:00"),
    "window_rows": 28 * 24,
    "test_observed_rows": 670,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def read_split(name: str) -> pd.DataFrame:
    frame = pd.read_csv(ROOT / "data" / "processed" / f"{name}.csv")
    require("datetime" in frame, f"{name}.csv is missing datetime.")
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    return frame


def main() -> None:
    outputs = ROOT / "outputs"
    metadata = json.loads((outputs / "pipeline_metadata.json").read_text(encoding="utf-8"))
    require(
        pd.Timestamp(metadata["validation_start"]) == EXPECTED["validation_start"],
        "Validation start changed from the protected split boundary.",
    )
    require(
        pd.Timestamp(metadata["validation_end"]) == EXPECTED["validation_end"],
        "Validation end changed from the protected split boundary.",
    )
    require(
        pd.Timestamp(metadata["test_start"]) == EXPECTED["test_start"],
        "Test start changed from the protected split boundary.",
    )
    require(
        pd.Timestamp(metadata["test_end"]) == EXPECTED["test_end"],
        "Test end changed from the protected split boundary.",
    )

    train = read_split("train")
    validation = read_split("validation")
    test = read_split("test")
    require(train["datetime"].min() == EXPECTED["training_start"], "Training start changed.")
    require(train["datetime"].max() == EXPECTED["training_end"], "Training end changed.")
    require(validation["datetime"].min() == EXPECTED["validation_start"], "Validation start mismatch.")
    require(validation["datetime"].max() == EXPECTED["validation_end"], "Validation end mismatch.")
    require(test["datetime"].min() == EXPECTED["test_start"], "Test start mismatch.")
    require(test["datetime"].max() == EXPECTED["test_end"], "Test end mismatch.")
    require(train["datetime"].max() < validation["datetime"].min(), "Training overlaps validation.")
    require(validation["datetime"].max() < test["datetime"].min(), "Validation overlaps test.")
    print("PASS: chronological train/validation/test boundaries are unchanged")

    selected_features = metadata["selected_feature_columns"]
    prohibited = {"cnt", "casual", "registered", "weathersit"}
    require(not prohibited.intersection(selected_features), "A target/component/raw-weather field is selected.")
    require(metadata["selected_weather_input_mode"] == "none", "Production weather mode is not the documented no-weather mode.")
    require(not set(WEATHER_FEATURES).intersection(selected_features), "Selected model unexpectedly uses weather features.")
    require(set(selected_features).issubset(FEATURES), "Selected feature list contains unknown fields.")
    raw = load_hourly_data(ROOT)
    poison = future_poisoning_test(raw, EXPECTED["test_start"])
    require(bool(poison["passed"]), f"Future poisoning changed inputs: {poison['changed_features']}")
    print(f"PASS: selected inputs are leakage-safe; live future-poisoning check covered {poison['features_checked']} inputs")

    validation_forecast = pd.read_csv(outputs / "catboost_validation.csv")
    reliability_evidence = validation_error_evidence(validation_forecast, raw, train)
    band_coverage = validation_band_report(validation_forecast, raw, train)
    require(
        int(band_coverage["observed_rows"]) == EXPECTED["test_observed_rows"],
        "Validation band coverage did not use all 670 observed hours.",
    )
    require(
        float(band_coverage["unusual_width"]) > float(band_coverage["normal_width"]),
        "Unusual-day planning bands are not wider than ordinary-day bands.",
    )
    print(
        "PASS: validation reliability evidence "
        f"shows unusual-day MAE {reliability_evidence['unusual_daily_mae']:.2f} "
        f"vs ordinary-day MAE {reliability_evidence['normal_daily_mae']:.2f}; "
        f"band coverage {band_coverage['coverage_percent']:.1f}% overall, "
        f"{band_coverage['unusual_coverage_percent']:.1f}% on unusual hours"
    )

    forecast = pd.read_csv(outputs / "final_test_forecasts.csv")
    forecast["datetime"] = pd.to_datetime(forecast["datetime"])
    forecast["forecast_date"] = pd.to_datetime(forecast["forecast_date"])
    expected_times = pd.date_range(EXPECTED["test_start"], EXPECTED["test_end"], freq="h")
    require(len(forecast) == EXPECTED["window_rows"], "Final test forecast must contain 672 hourly rows.")
    require(forecast["datetime"].is_unique, "Final test forecast contains duplicate timestamps.")
    require(forecast["datetime"].tolist() == expected_times.tolist(), "Final test forecast timestamps are incomplete or out of order.")
    require(
        forecast.groupby("forecast_date").size().eq(24).all(),
        "Every final test date must contain 24 forecast rows.",
    )
    require(
        forecast["actual_available"].astype(bool).equals(forecast["cnt"].notna()),
        "Actual-availability flags do not match observed targets.",
    )
    require(int(forecast["actual_available"].astype(bool).sum()) == EXPECTED["test_observed_rows"], "Unexpected number of observed test hours.")
    predictions = forecast["prediction"].to_numpy(dtype=float)
    require(np.isfinite(predictions).all(), "Final test predictions contain non-finite values.")
    require((predictions >= 0).all(), "Final test predictions contain negative values.")
    require(
        int(metadata["test_forecast_rows"]) == len(forecast)
        and int(metadata["test_actual_rows"]) == EXPECTED["test_observed_rows"],
        "Pipeline metadata row counts do not match forecast artifacts.",
    )
    require((ROOT / "models" / "catboost_model.cbm").is_file(), "Selected CatBoost model artifact is missing.")
    print("PASS: 672 test forecasts, 670 observed actuals, finite nonnegative predictions, and model artifact")

    comparison = pd.read_csv(outputs / "model_comparison.csv")
    required_models = {
        "CatBoost",
        "Seasonal Profile",
        "Same hour last week",
        "Ridge",
        "SARIMAX",
        "Oracle weather",
        "LightGBM",
        "Assumed weather 1x",
        "Assumed weather 2x",
        "Assumed weather 3x",
    }
    require(required_models.issubset(set(comparison["Model"])), "Model comparison is missing a required model.")
    metric_columns = [
        "Validation MAE",
        "Validation RMSE",
        "Validation WAPE (%)",
        "Test MAE",
        "Test RMSE",
        "Test WAPE (%)",
        "28-day runtime (s)",
        "Uses weather",
        "Leakage safe",
        "Selectable",
        "Forecast-time status",
        "Selected",
    ]
    require(set(metric_columns).issubset(comparison.columns), "Model comparison is missing required metrics.")
    numeric_metrics = [
        "Validation MAE",
        "Validation RMSE",
        "Validation WAPE (%)",
        "Test MAE",
        "Test RMSE",
        "Test WAPE (%)",
        "28-day runtime (s)",
    ]
    require(np.isfinite(comparison[numeric_metrics].to_numpy(dtype=float)).all(), "Model comparison contains non-finite metrics.")
    scenario_mask = comparison["Model"].astype(str).str.startswith("Assumed weather ")
    operational = comparison.loc[
        (comparison["Model"] != "Oracle weather") & ~scenario_mask
    ]
    require(operational["Leakage safe"].astype(bool).all(), "An operational comparison model is not marked leakage-safe.")
    require(not operational["Uses weather"].astype(bool).any(), "An operational comparison model unexpectedly uses weather.")
    weather_scenarios = comparison.loc[scenario_mask]
    require(
        weather_scenarios["Leakage safe"].astype(bool).all()
        and weather_scenarios["Uses weather"].astype(bool).all()
        and not weather_scenarios["Selected"].astype(bool).any(),
        "Assumed-weather rows must be explicit, leakage-checked, non-selected scenarios.",
    )
    require(
        not weather_scenarios["Selectable"].astype(bool).any(),
        "An assumed-weather scenario is selectable without validation evidence.",
    )
    oracle = comparison.loc[comparison["Model"] == "Oracle weather"].iloc[0]
    require(not bool(oracle["Leakage safe"]), "Oracle weather must be flagged as leakage-unsafe.")
    require(bool(oracle["Uses weather"]), "Oracle weather must be flagged as using weather.")
    require(not bool(oracle["Selectable"]), "Oracle weather must never be selectable.")
    require(not bool(oracle["Selected"]), "Oracle weather must never be selected.")
    require(
        oracle["Forecast-time status"] == "Not usable: uses future weather",
        "Oracle weather has no explicit future-weather warning.",
    )
    require(
        metadata["oracle_weather_status"]
        == "Not usable: uses future weather; excluded from selection and forecast selector",
        "Oracle weather metadata does not document its non-operational status.",
    )
    oracle_forecast = pd.read_csv(outputs / "oracle_weather_test.csv")
    oracle_forecast["datetime"] = pd.to_datetime(oracle_forecast["datetime"])
    observed_weather = raw.loc[:, ["datetime", "weathersit"]]
    oracle_weather = oracle_forecast.merge(
        observed_weather,
        on="datetime",
        how="left",
        suffixes=("_forecast", "_observed"),
        validate="one_to_one",
    )
    require(
        np.allclose(
            oracle_weather["weathersit_forecast"].to_numpy(dtype=float),
            oracle_weather["weathersit_observed"].to_numpy(dtype=float),
            rtol=0,
            atol=0,
            equal_nan=True,
        ),
        "Oracle weather rows do not match target-day observed weather.",
    )
    oracle_metrics = forecast_metrics(oracle_forecast)
    for metric, column in [("MAE", "Test MAE"), ("RMSE", "Test RMSE"), ("WAPE", "Test WAPE (%)")]:
        require(
            np.isclose(float(oracle[column]), float(oracle_metrics[metric])),
            f"Oracle weather {column} does not match its forecast artifact.",
        )
    require(comparison["Selected"].astype(bool).sum() == 1, "Exactly one comparison model must be selected.")
    selected_model = comparison.loc[comparison["Selected"].astype(bool)].iloc[0]
    require(selected_model["Model"] == "CatBoost", "The selected model is not CatBoost.")
    catboost_validation_mae = float(selected_model["Validation MAE"])
    require(
        catboost_validation_mae
        <= float(
            comparison.loc[
                comparison["Selectable"].astype(bool)
                & comparison["Leakage safe"].astype(bool),
                "Validation MAE",
            ].min()
        )
        + 1e-10,
        "Selected model is not best by validation MAE among selectable safe models.",
    )
    print(
        "PASS: comparison includes operational, LightGBM, assumed-weather and Oracle rows; "
        "selection uses validation only"
    )

    tuning = pd.read_csv(outputs / "tuning_results.csv")
    tuning_factors = {
        "Training window",
        "Lag feature set",
        "Weather input mode",
        "CatBoost depth",
        "CatBoost iterations",
    }
    require(tuning_factors.issubset(set(tuning["factor"])), "One-factor tuning results are incomplete.")
    selected_tuning = tuning.loc[tuning["Selected"].astype(bool)]
    require(
        len(selected_tuning) == len(tuning_factors)
        and set(selected_tuning["factor"]) == tuning_factors,
        "Every one-factor tuning table must mark its production setting.",
    )
    expected_tuning = {
        "Training window": ("training_window", metadata["selected_training_window"]),
        "Lag feature set": ("lag_feature_set", metadata["selected_lag_feature_set"]),
        "Weather input mode": ("weather_input_mode", metadata["selected_weather_input_mode"]),
        "CatBoost depth": ("depth", metadata["selected_settings"]["depth"]),
        "CatBoost iterations": ("iterations", metadata["selected_settings"]["iterations"]),
    }
    for factor, (column, expected_value) in expected_tuning.items():
        selected_row = selected_tuning.loc[selected_tuning["factor"] == factor].iloc[0]
        require(
            str(selected_row[column]) == str(expected_value),
            f"Tuning result and metadata disagree for {factor}.",
        )
    require(
        {"full", "365 days", "180 days", "90 days"}.issubset(set(tuning["training_window"])),
        "Training-window tuning does not include full, 365, 180, and 90 days.",
    )
    require(
        {"none", "last observed", "trailing", "climatology"}.issubset(
            set(tuning["weather_input_mode"])
        ),
        "Weather-mode tuning is incomplete.",
    )
    require(
        {"MAE difference vs selected", "Paired daily-MAE 95% low", "Paired daily-MAE 95% high", "Noise assessment"}.issubset(tuning.columns),
        "Tuning artifacts are missing paired noise evidence.",
    )
    print("PASS: expanded validation-only tuning marks the unchanged production setting in every factor table")


if __name__ == "__main__":
    main()
