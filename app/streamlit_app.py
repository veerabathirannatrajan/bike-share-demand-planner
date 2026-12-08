"""Minimal light glass-card dashboard for the Bike-Share Demand Planner."""

from __future__ import annotations

import base64
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from catboost import CatBoostRegressor, Pool

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
PROCESSED = ROOT / "data" / "processed"
ASSET = ROOT / "vino.glb"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))
from theme import theme_styles  # noqa: E402
from forecasting import load_hourly_data  # noqa: E402
from explanations import (  # noqa: E402
    MIN_CITED_EFFECT,
    cited_driver_effects,
    day_level_paragraph,
    direct_model_peak_paragraph,
    grouped_peak_paragraph,
    grouped_shap_deltas,
    driver_groups_for,
    hour_label,
    round_rentals_to_ten,
    select_reference_dates,
)
from explanation_audit import (  # noqa: E402
    counterfactual_group_effects,
    future_poisoning_test,
    identical_reference_groups,
    summarize_group_counterfactuals,
)
from evaluation import paired_forecast_metrics  # noqa: E402
from reliability import (  # noqa: E402
    abnormal_demand_dates,
    forecast_time_signals,
    reliability_badge,
    validation_band_report,
    validation_error_evidence,
)
from recommendations import forecast_recommendation, rebalancing_windows  # noqa: E402

st.set_page_config(page_title="Bike-Share Demand Planner", layout="wide", initial_sidebar_state="expanded")

@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(OUTPUTS / name)


@st.cache_data
def load_features(name: str) -> pd.DataFrame:
    frame = pd.read_csv(PROCESSED / name)
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    return frame


@st.cache_data
def load_raw_history() -> pd.DataFrame:
    return load_hourly_data(ROOT)


@st.cache_data
def load_meta() -> dict:
    return json.loads((OUTPUTS / "pipeline_metadata.json").read_text(encoding="utf-8"))


@st.cache_data
def load_glb() -> str:
    return base64.b64encode(ASSET.read_bytes()).decode("ascii")


@st.cache_resource
def catboost_model() -> CatBoostRegressor:
    model = CatBoostRegressor()
    model.load_model(ROOT / "models" / "catboost_model.cbm")
    return model


@st.cache_resource
def catboost_validation_model() -> CatBoostRegressor:
    model = CatBoostRegressor()
    model.load_model(ROOT / "models" / "catboost_validation.cbm")
    return model


required = [
    "pipeline_metadata.json", "final_test_forecasts.csv", "final_test_baseline.csv", "final_test_sarimax.csv",
    "catboost_validation.csv", "baseline_validation.csv", "sarimax_validation.csv", "model_comparison.csv",
    "tuning_results.csv", "final_test_shap_values.csv", "final_test_shap_feature_importance.csv",
    "catboost_shap_values.csv", "catboost_shap_feature_importance.csv",
    "sarimax_reference_history.csv",
]
missing = [name for name in required if not (OUTPUTS / name).exists()]
missing_models = [
    name for name in ["catboost_model.cbm", "catboost_validation.cbm"]
    if not (ROOT / "models" / name).exists()
]
missing.extend(f"models\\{name}" for name in missing_models)
if missing:
    st.error("Run src\\run_pipeline.py first.")
    st.stop()

meta = load_meta()
test = load_csv("final_test_forecasts.csv")
test_baseline = load_csv("final_test_baseline.csv")
test_sarimax = load_csv("final_test_sarimax.csv")
validation = load_csv("catboost_validation.csv")
validation_baseline = load_csv("baseline_validation.csv")
validation_sarimax = load_csv("sarimax_validation.csv")
comparison = load_csv("model_comparison.csv")
tuning = load_csv("tuning_results.csv")
test_shap = load_csv("final_test_shap_values.csv")
test_importance = load_csv("final_test_shap_feature_importance.csv")
validation_shap = load_csv("catboost_shap_values.csv")
validation_importance = load_csv("catboost_shap_feature_importance.csv")
sarimax_reference = load_csv("sarimax_reference_history.csv")
train_features = load_features("train_features.csv")
validation_features = load_features("validation_features.csv")
training_history = load_features("train.csv")
raw_history = load_raw_history()

all_frames = [
    test, test_baseline, test_sarimax, validation, validation_baseline,
    validation_sarimax, test_shap, validation_shap, sarimax_reference,
]
for frame in all_frames:
    frame["datetime"] = pd.to_datetime(frame["datetime"])
for frame in [test, test_baseline, test_sarimax, validation, validation_baseline, validation_sarimax]:
    frame["actual_available"] = frame.get("actual_available", frame["cnt"].notna()).astype(bool)
    frame["date"] = frame["datetime"].dt.normalize()


def frame_for(model: str, period: str) -> pd.DataFrame:
    if period == "Final test period":
        return {"CatBoost": test, "Seasonal Profile": test_baseline, "SARIMAX": test_sarimax}[model].copy()
    return {"CatBoost": validation, "Seasonal Profile": validation_baseline, "SARIMAX": validation_sarimax}[model].copy()


@st.cache_data
def cached_validation_reports(
    model_name: str,
) -> tuple[dict[str, float | int | None], dict[str, float | int]]:
    validation_frame = frame_for(model_name, "Validation period")
    dates = pd.to_datetime(validation_frame["datetime"]).dt.normalize().unique()
    signals_by_date = {
        pd.Timestamp(target): forecast_time_signals(
            raw_history,
            target,
            training_history,
        )
        for target in dates
    }
    return (
        validation_error_evidence(
            validation_frame,
            raw_history,
            training_history,
            signals_by_date=signals_by_date,
        ),
        validation_band_report(
            validation_frame,
            raw_history,
            training_history,
            signals_by_date=signals_by_date,
        ),
    )


@st.cache_data
def cached_validation_band(model_name: str) -> dict[str, float | int]:
    return cached_validation_reports(model_name)[1]


@st.cache_data
def cached_validation_error_evidence(model_name: str) -> dict[str, float | int | None]:
    return cached_validation_reports(model_name)[0]


@st.cache_data
def cached_forecast_signals(target_date: str) -> dict[str, float | int | bool | None]:
    return forecast_time_signals(raw_history, target_date, training_history)


@st.cache_data
def explanation_history(model_name: str, period: str, before_date: str) -> pd.DataFrame:
    cutoff = pd.Timestamp(before_date).normalize()
    feature_history = pd.concat(
        [train_features, validation_features, test],
        ignore_index=True,
    )
    feature_history = feature_history.loc[
        feature_history["datetime"].dt.normalize() < cutoff
    ].copy()

    if model_name == "CatBoost":
        predictor = catboost_validation_model() if period == "Validation period" else catboost_model()
        feature_history["prediction"] = np.clip(
            predictor.predict(feature_history[predictor.feature_names_]), 0, None
        )
        return feature_history

    if model_name == "Seasonal Profile":
        feature_history["prediction"] = feature_history["same_hour_mean_4w"]
        return feature_history

    if model_name == "SARIMAX":
        sarimax_frames = [sarimax_reference]
        if period == "Validation period":
            sarimax_frames.append(validation_sarimax)
        else:
            sarimax_frames.extend([validation_sarimax, test_sarimax])
        forecasts = pd.concat(sarimax_frames, ignore_index=True)
        calendar = pd.concat(
            [
                train_features[["datetime", "holiday"]],
                validation_features[["datetime", "holiday"]],
                test[["datetime", "holiday"]],
            ],
            ignore_index=True,
        ).drop_duplicates("datetime")
        forecasts = forecasts.merge(calendar, on="datetime", how="left", validate="one_to_one")
        forecasts["date"] = forecasts["datetime"].dt.normalize()
        return forecasts.loc[forecasts["date"] < cutoff].copy()

    raise ValueError(f"Unknown forecast model: {model_name}")


@st.cache_data
def cached_test_group_audit() -> pd.DataFrame:
    predictor = catboost_model()
    model_features = list(predictor.feature_names_)
    history = pd.concat(
        [train_features, validation_features, test],
        ignore_index=True,
    )
    history = history.copy()
    history["prediction"] = np.clip(predictor.predict(history[model_features]), 0, None)
    history["date"] = history["datetime"].dt.normalize()
    audit_rows: list[dict[str, object]] = []

    for target_date in sorted(test["date"].unique()):
        target = pd.Timestamp(target_date)
        target_rows = test.loc[test["date"] == target].copy()
        excluded_dates = abnormal_demand_dates(
            raw_history,
            training_history,
            target,
        )
        reference_dates = select_reference_dates(
            history,
            target,
            excluded_dates=excluded_dates,
        )
        reference_rows = history.loc[history["date"].isin(reference_dates)]

        for _, peak in target_rows.nlargest(3, "prediction").iterrows():
            reference_hour = reference_rows.loc[
                reference_rows["datetime"].dt.hour == peak["datetime"].hour
            ].sort_values("date")
            reference_mean, claimed_effects = catboost_peak_effects(
                predictor,
                peak,
                reference_hour,
                test_shap,
            )
            model_features = list(predictor.feature_names_)
            selected_features = pd.DataFrame([peak[model_features].to_dict()])
            cited_effects = {
                group: effect
                for group, effect in claimed_effects.items()
                if abs(effect) >= MIN_CITED_EFFECT
            }
            identical_groups = identical_reference_groups(
                selected_features,
                reference_hour,
                model_features,
            )
            evaluated_groups = [
                group for group in cited_effects if group not in identical_groups
            ]
            repredicted_effects: dict[str, float] = {}
            if evaluated_groups:
                _, repredicted_effects = counterfactual_group_effects(
                    predictor,
                    selected_features,
                    reference_hour,
                    model_features,
                    groups_to_evaluate=evaluated_groups,
                )
            additivity_error = abs(
                sum(claimed_effects.values())
                - (float(peak["prediction"]) - reference_mean)
            )
            for group, claimed in cited_effects.items():
                audit_rows.append(
                    {
                        "Date": target.strftime("%Y-%m-%d"),
                        "Hour": hour_label(int(peak["datetime"].hour)),
                        "Group": group,
                        "Claimed effect (rentals)": claimed,
                        "Re-predicted effect (rentals)": (
                            np.nan
                            if group in identical_groups
                            else repredicted_effects[group]
                        ),
                        "identical_to_reference": group in identical_groups,
                        "Additivity error (rentals)": additivity_error,
                    }
                )
    return pd.DataFrame(audit_rows)


def chart_layout(fig: go.Figure, height: int = 370) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, sans-serif",
            color="#f4f7f5" if theme_mode == "Glass" else "#1c2b2e",
            size=14,
        ),
        margin=dict(l=10, r=12, t=30, b=12),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.12,
            x=0,
            font=dict(color="#f4f7f5" if theme_mode == "Glass" else "#1c2b2e"),
        ),
        xaxis=dict(
            gridcolor="rgba(128,145,145,.24)",
            zeroline=False,
            tickfont=dict(color="#f4f7f5" if theme_mode == "Glass" else "#1c2b2e"),
        ),
        yaxis=dict(
            gridcolor="rgba(128,145,145,.24)",
            zeroline=False,
            tickfont=dict(color="#f4f7f5" if theme_mode == "Glass" else "#1c2b2e"),
        ),
    )
    return fig


def reason_figure(effects: dict[str, float] | None) -> go.Figure | None:
    if not effects:
        return None
    cited = cited_driver_effects(effects)
    if not cited:
        return None
    groups = list(cited)
    values = [round_rentals_to_ten(cited[group]) for group in groups]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=groups,
            orientation="h",
            marker_color=[
                "#2e9e6b" if value >= 0 else "#d64545" for value in values
            ],
            text=[f"{value:+,}" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: about %{x:+,.0f} rentals<extra></extra>",
        )
    )
    maximum = max(abs(value) for value in values)
    chart_layout(fig, height=max(145, 52 + 27 * len(groups)))
    fig.update_layout(
        showlegend=False,
        margin=dict(l=8, r=38, t=6, b=8),
        xaxis=dict(
            title="rental difference",
            range=[-maximum * 1.3, maximum * 1.3],
            zeroline=True,
            zerolinecolor="rgba(128,145,145,.5)",
        ),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def catboost_peak_effects(
    predictor: CatBoostRegressor,
    peak: pd.Series,
    reference_hour: pd.DataFrame,
    shap_values: pd.DataFrame,
) -> tuple[float, dict[str, float]]:
    model_features = list(predictor.feature_names_)
    selected = shap_values.loc[shap_values["datetime"] == peak["datetime"]]
    if selected.empty:
        raise ValueError(f"No SHAP explanation is available for {peak['datetime']}.")
    shap_row = selected.iloc[0]
    selected_shap = {
        feature: float(shap_row[f"shap_{feature}"]) for feature in model_features
    }
    reference_contributions = predictor.get_feature_importance(
        data=Pool(reference_hour[model_features]),
        type="ShapValues",
    )
    reference_shap = [
        {
            feature: float(reference_contributions[index, position])
            for position, feature in enumerate(model_features)
        }
        for index in range(len(reference_hour))
    ]
    reference_predictions = np.clip(
        predictor.predict(reference_hour[model_features]),
        0,
        None,
    ).tolist()
    effects = grouped_shap_deltas(
        selected_shap,
        reference_shap,
        float(peak["prediction"]),
        reference_predictions,
        feature_names=model_features,
    )
    return float(np.mean(reference_predictions)), effects


def catboost_within_day_effects(
    predictor: CatBoostRegressor,
    peak: pd.Series,
    day: pd.DataFrame,
    shap_values: pd.DataFrame,
) -> tuple[float, dict[str, float]]:
    model_features = list(predictor.feature_names_)
    day_rows = day.sort_values("datetime")
    selected_rows = shap_values.loc[
        shap_values["datetime"].isin(day_rows["datetime"])
    ].sort_values("datetime")
    if len(day_rows) != 24 or len(selected_rows) != 24:
        raise ValueError("Peak explanations require a full day of forecast and reason rows.")

    selected_shap_row = selected_rows.loc[
        selected_rows["datetime"] == peak["datetime"]
    ].iloc[0]
    selected_shap = {
        feature: float(selected_shap_row[f"shap_{feature}"])
        for feature in model_features
    }
    average_shap = [
        {
            feature: float(selected_rows[f"shap_{feature}"].mean())
            for feature in model_features
        }
    ]
    raw_predictions = predictor.predict(day_rows[model_features])
    selected_prediction = float(
        predictor.predict(pd.DataFrame([peak[model_features].to_dict()]))[0]
    )
    average_prediction = float(np.mean(raw_predictions))
    effects = grouped_shap_deltas(
        selected_shap,
        average_shap,
        selected_prediction,
        [average_prediction],
        feature_names=model_features,
    )
    return average_prediction, effects


def catboost_day_effects(
    predictor: CatBoostRegressor,
    day: pd.DataFrame,
    reference_rows: pd.DataFrame,
    shap_values: pd.DataFrame,
) -> dict[str, float]:
    model_features = list(predictor.feature_names_)
    selected_rows = shap_values.loc[
        shap_values["datetime"].isin(day["datetime"])
    ].sort_values("datetime")
    references = reference_rows.sort_values(["date", "datetime"]).reset_index(drop=True)
    if len(selected_rows) != 24 or len(references) != 8 * 24:
        raise ValueError("Day-level explanations require 24 selected and 192 reference hours.")

    reference_contributions = predictor.get_feature_importance(
        data=Pool(references[model_features]),
        type="ShapValues",
    )
    reference_predictions = predictor.predict(references[model_features]).reshape(8, 24)
    selected_predictions = predictor.predict(
        day.sort_values("datetime")[model_features]
    )
    effects = {group: 0.0 for group in driver_groups_for(model_features)}

    for hour_index, (_, selected_shap_row) in enumerate(selected_rows.iterrows()):
        selected_shap = {
            feature: float(selected_shap_row[f"shap_{feature}"])
            for feature in model_features
        }
        reference_shap = [
            {
                feature: float(
                    reference_contributions[day_index * 24 + hour_index, position]
                )
                for position, feature in enumerate(model_features)
            }
            for day_index in range(8)
        ]
        hourly_effects = grouped_shap_deltas(
            selected_shap,
            reference_shap,
            float(selected_predictions[hour_index]),
            reference_predictions[:, hour_index],
            feature_names=model_features,
        )
        for group, effect in hourly_effects.items():
            effects[group] += effect

    raw_output_difference = float(
        selected_predictions.sum() - reference_predictions.sum(axis=1).mean()
    )
    if not np.isclose(sum(effects.values()), raw_output_difference, rtol=0, atol=1e-5):
        raise AssertionError("Daily grouped SHAP effects do not match the raw model-output difference.")
    return effects


@st.cache_data(show_spinner=False)
def forecast_explanations(
    model_name: str,
    period: str,
    day: pd.DataFrame,
    shap_values: pd.DataFrame,
) -> tuple[
    str,
    list[str],
    list[pd.Timestamp],
    float,
    dict[str, float] | None,
    list[dict[str, float]],
]:
    target_date = pd.Timestamp(day["datetime"].iloc[0]).normalize()
    history = explanation_history(model_name, period, target_date.date().isoformat())
    history["date"] = history["datetime"].dt.normalize()
    excluded_dates = abnormal_demand_dates(
        raw_history,
        training_history,
        target_date,
    )
    reference_dates = select_reference_dates(
        history,
        target_date,
        excluded_dates=excluded_dates,
    )
    reference_rows = history.loc[history["date"].isin(reference_dates)].copy()
    reference_daily = reference_rows.groupby("date")["prediction"].sum()
    reference_total = float(reference_daily.mean())
    forecast_total = float(day["prediction"].sum())

    day_effects: dict[str, float] | None = None
    if model_name == "CatBoost":
        model = (
            catboost_validation_model()
            if period == "Validation period"
            else catboost_model()
        )
        day_effects = catboost_day_effects(
            model,
            day,
            reference_rows,
            shap_values,
        )
    daily_text = day_level_paragraph(
        model_name,
        target_date,
        forecast_total,
        reference_total,
        reference_dates,
        day_effects,
    )
    peak_texts: list[str] = []
    peak_reason_effects: list[dict[str, float]] = []
    for _, peak in day.nlargest(3, "prediction").sort_values("datetime").iterrows():
        hour = int(peak["datetime"].hour)
        reference_hour = reference_rows.loc[
            reference_rows["datetime"].dt.hour == hour
        ].sort_values("date")
        reference_prediction = float(reference_hour["prediction"].mean())
        label = hour_label(hour)
        if model_name == "CatBoost":
            reference_prediction, effects = catboost_peak_effects(
                model,
                peak,
                reference_hour,
                shap_values,
            )
            day_average_prediction, within_day_effects = catboost_within_day_effects(
                model,
                peak,
                day,
                shap_values,
            )
            peak_texts.append(
                grouped_peak_paragraph(
                    label,
                    float(peak["prediction"]),
                    reference_prediction,
                    effects,
                    target_date=target_date,
                    reference_dates=reference_dates,
                    within_day_effects=within_day_effects,
                    day_average_prediction=day_average_prediction,
                )
            )
            peak_reason_effects.append(within_day_effects)
        else:
            peak_texts.append(
                direct_model_peak_paragraph(
                    model_name,
                    label,
                    float(peak["prediction"]),
                    reference_prediction,
                )
            )
            peak_reason_effects.append({})
    return (
        daily_text,
        peak_texts,
        reference_dates,
        reference_total,
        day_effects,
        peak_reason_effects,
    )


with st.sidebar:
    st.markdown(
        "<div class='brand'><h1>Bike-share<br>Demand Planner</h1>"
        "<p>Hourly planning view</p></div>",
        unsafe_allow_html=True,
    )
    theme_mode = st.segmented_control(
        "Theme",
        ["Clean", "Glass"],
        default="Clean",
        key="theme_mode",
        help="Choose the light, paper-like view or the dark translucent view.",
        width="stretch",
    )
    with st.expander("Advanced", expanded=False):
        selected_period = st.segmented_control(
            "Forecast window",
            ["Final test period", "Practice period (used for tuning)"],
            default="Final test period",
            key="forecast_window",
            help="The practice period is used to compare and tune settings.",
            width="stretch",
        )
    period = (
        "Validation period"
        if selected_period == "Practice period (used for tuning)"
        else "Final test period"
    )
    date_values = sorted(frame_for("CatBoost", period)["date"].dt.date.unique())
    saved_date = st.session_state.get("forecast_date", date_values[0])
    date_value = min(max(saved_date, date_values[0]), date_values[-1])
    selected_date = st.date_input(
        "Date",
        value=date_value,
        min_value=date_values[0],
        max_value=date_values[-1],
        format="DD/MM/YYYY",
        key="forecast_date",
        help="Dates are limited to the selected forecast window.",
    )
    model_labels = {
        "Best model (CatBoost)": "CatBoost",
        "Simple baseline (Seasonal Profile)": "Seasonal Profile",
        "Calendar model (SARIMAX)": "SARIMAX",
    }
    selected_model_label = st.selectbox(
        "Model",
        list(model_labels),
        index=0,
        key="model_choice",
        help="Best model is the accuracy-selected forecast; the others are simpler comparisons.",
    )
    model = model_labels[selected_model_label]
    show_range = st.toggle(
        "Show uncertainty range",
        value=True,
        help="Show the planning range measured on the practice period.",
    )
    if ASSET.exists():
        st.iframe(
            f"""
            <html>
            <head>
              <style>
                html, body {{ margin: 0; width: 100%; height: 150px; overflow: hidden; overscroll-behavior: none; }}
                model-viewer {{ display: block; width: 100%; height: 150px; background: transparent; border: 1px solid rgba(128,145,145,.35); border-radius: 14px; box-sizing: border-box; }}
              </style>
              <script type="module" src="https://unpkg.com/@google/model-viewer@4.0.0/dist/model-viewer.min.js"></script>
            </head>
            <body>
              <model-viewer src="data:model/gltf-binary;base64,{load_glb()}" camera-controls auto-rotate rotation-per-second="7deg" shadow-intensity=".5" exposure=".95"></model-viewer>
            </body>
            </html>
            """,
            height=150,
            alt="Small optional 3D preview of the bike-share vehicle",
        )

st.markdown(theme_styles(theme_mode or "Clean"), unsafe_allow_html=True)

nav = st.segmented_control(
    "Page",
    ["Forecast", "Compare", "Audit"],
    default="Forecast",
    label_visibility="collapsed",
    key="main_page",
    width="stretch",
)
current = frame_for(model, period)
day = current.loc[current["date"].dt.date == selected_date].copy()
period_metrics = paired_forecast_metrics(current, frame_for("Seasonal Profile", period))
current_score = period_metrics["selected"]
baseline_score = period_metrics["baseline"]
improvement = float(period_metrics["improvement_percent"])
daily_metrics = paired_forecast_metrics(
    day,
    frame_for("Seasonal Profile", period).loc[
        lambda frame: frame["date"].dt.date == selected_date
    ],
)
selected_day_score = daily_metrics["selected"]
signals = cached_forecast_signals(selected_date.isoformat())
reliability_level, reliability_reasons = reliability_badge(signals)
validation_error = cached_validation_error_evidence(model)
validation_band = cached_validation_band(model)
interval = float(
    validation_band["unusual_width"]
    if reliability_level != "High"
    else validation_band["normal_width"]
)

if nav == "Forecast":
    (
        day_explanation,
        peak_explanations,
        reference_dates,
        reference_total,
        day_effects,
        peak_reason_effects,
    ) = forecast_explanations(
        model,
        period,
        day,
        test_shap if period == "Final test period" else validation_shap,
    )
    forecast_total = float(day["prediction"].sum())
    typical_difference = forecast_total - reference_total
    peak_rows = day.nlargest(3, "prediction").sort_values("datetime")
    busiest = day.loc[day["prediction"].idxmax()]
    confidence_color = {
        "High": "#2e9e6b",
        "Medium": "#d99a00",
        "Low": "#d64545",
    }[reliability_level]
    period_label = (
        "Final check period"
        if period == "Final test period"
        else "Practice period (used for tuning)"
    )
    one_line_reason = reliability_reasons[0]
    st.markdown(
        f"<div class='hero'>"
        f"<span class='hero-title'>{pd.Timestamp(selected_date):%A, %d %B %Y}</span>"
        f"<span class='model-pill'>{selected_model_label}</span>"
        f"<span class='confidence-pill' style='background:{confidence_color};color:#fff'>"
        f"{reliability_level} confidence</span>"
        f"<span class='hero-reason'>{one_line_reason}</span></div>",
        unsafe_allow_html=True,
    )
    st.caption(period_label)
    if reliability_level != "High":
        st.warning(
            "Treat this estimate as less certain. Tomorrow's weather is not known yet.",
            title=f"{reliability_level} confidence: {one_line_reason}",
        )

    st.markdown("<div class='section-heading'>Tomorrow at a glance</div>", unsafe_allow_html=True)
    with st.container(key="glance_cards"):
        cards = st.columns(4)
        rounded_total = round_rentals_to_ten(forecast_total)
        rounded_difference = round_rentals_to_ten(typical_difference)
        with cards[0].container(border=True, height="stretch"):
            st.metric(
                "Expected rentals",
                f"{rounded_total:,}",
                help="The total of the 24 hourly forecasts for this day.",
            )
            st.caption("Total across all 24 hours.")
        with cards[1].container(border=True, height="stretch"):
            st.metric(
                "Compared with typical",
                f"{rounded_difference:+,}",
                help="Compared with the model's average output on eight prior comparable weekdays.",
            )
            if rounded_difference > 0:
                st.markdown(
                    f"<p class='operator-delta-positive'>"
                    f"↑ {rounded_difference:,} more rentals than typical</p>",
                    unsafe_allow_html=True,
                )
            elif rounded_difference < 0:
                st.markdown(
                    f"<p class='operator-delta-negative'>"
                    f"↓ {abs(rounded_difference):,} fewer rentals than typical</p>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption("About the same as a typical day.")
        with cards[2].container(border=True, height="stretch"):
            st.metric(
                "Busiest hour",
                hour_label(int(busiest["datetime"].hour)),
                help="The hour with the highest forecast.",
            )
            st.caption(
                f"About {round_rentals_to_ten(float(busiest['prediction'])):,} rentals expected."
            )
        with cards[3].container(border=True, height="stretch"):
            st.metric(
                "Confidence",
                reliability_level,
                help="Based only on calendar and history available before the forecast date.",
            )
            st.caption("Tomorrow's weather is unknown.")

    st.markdown("<div class='section-heading'>Hourly plan</div>", unsafe_allow_html=True)
    chart_col, peak_col = st.columns([1.55, 1])
    with chart_col:
        with st.container(border=True):
            st.markdown("<div class='card-heading'>Expected demand by hour</div>", unsafe_allow_html=True)
        fig = go.Figure()
        if show_range:
            lower = np.maximum(0, day["prediction"] - interval)
            upper = day["prediction"] + interval
            fig.add_trace(
                go.Scatter(
                    x=day["datetime"],
                    y=lower,
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=day["datetime"],
                    y=upper,
                    mode="lines",
                    fill="tonexty",
                    fillcolor="rgba(47,184,176,.16)",
                    line=dict(width=0),
                    name="Planning range",
                    hoverinfo="skip",
                )
            )
        target_midnight = pd.Timestamp(selected_date)
        for window in rebalancing_windows(day):
            start = target_midnight + pd.Timedelta(hours=window.start_hour)
            end = target_midnight + pd.Timedelta(hours=window.end_hour)
            if window.starts_previous_day:
                start -= pd.Timedelta(days=1)
            if window.ends_next_day:
                end += pd.Timedelta(days=1)
            fig.add_vrect(
                x0=max(start, target_midnight),
                x1=min(end, target_midnight + pd.Timedelta(days=1)),
                fillcolor="rgba(217,154,0,.10)",
                line_width=0,
                layer="below",
            )
        hover_labels = [hour_label(int(hour)) for hour in day["datetime"].dt.hour]
        lower_hover = np.maximum(0, day["prediction"].to_numpy() - interval)
        upper_hover = day["prediction"].to_numpy() + interval
        fig.add_trace(
            go.Scatter(
                x=day["datetime"],
                y=day["prediction"],
                mode="lines+markers",
                name="Expected rentals",
                line=dict(color="#2fb8b0", width=3),
                marker=dict(size=5, color="#0f3d44"),
                customdata=np.column_stack([hover_labels, lower_hover, upper_hover]),
                hovertemplate=(
                    "%{customdata[0]}: about %{y:,.0f} rentals, likely "
                    "%{customdata[1]:,.0f}–%{customdata[2]:,.0f}<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=day["datetime"],
                y=day["cnt"].where(day["actual_available"], np.nan),
                mode="lines",
                name="Actual (for checking)",
                line=dict(color="#8a5a44", width=1.5, dash="dot"),
                hovertemplate="%{x|%I %p}: %{y:,.0f} actual rentals<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=peak_rows["datetime"],
                y=peak_rows["prediction"],
                mode="markers+text",
                name="Busiest hours",
                text=[hour_label(int(hour)) for hour in peak_rows["datetime"].dt.hour],
                textposition="top center",
                marker=dict(color="#d99a00", size=9, symbol="circle"),
                hoverinfo="skip",
            )
        )
        chart_layout(fig, height=400)
        visible_ticks = day.loc[day["datetime"].dt.hour % 3 == 0]
        fig.update_xaxes(
            tickmode="array",
            tickvals=visible_ticks["datetime"],
            ticktext=[
                hour_label(int(hour)) for hour in visible_ticks["datetime"].dt.hour
            ],
            title=None,
        )
        fig.update_yaxes(title="rentals", rangemode="tozero")
        st.plotly_chart(
            fig,
            width="stretch",
            alt="Hourly demand rises to three marked peak periods; the shaded band shows the planning range",
            config={"displayModeBar": False},
        )
    with peak_col:
        st.markdown("<div class='card-heading'>Top 3 busiest hours</div>", unsafe_allow_html=True)
        for rank, (_, peak) in enumerate(peak_rows.iterrows(), start=1):
            expected = float(peak["prediction"])
            with st.container(border=True):
                st.markdown(
                    f"<div class='card-heading'>{hour_label(int(peak['datetime'].hour))}</div>",
                    unsafe_allow_html=True,
                )
                st.metric(
                    "Expected rentals",
                    f"{round_rentals_to_ten(expected):,}",
                    help="Hourly forecast from the selected model.",
                    border=False,
                )
                st.caption(
                    f"Likely range: {max(0, round_rentals_to_ten(expected - interval)):,}"
                    f"–{round_rentals_to_ten(expected + interval):,} rentals"
                )

    st.markdown("<div class='section-heading'>Why this forecast</div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("<div class='card-heading'>Day summary</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='operator-copy'>{day_explanation}</div>", unsafe_allow_html=True)
        daily_reason_chart = reason_figure(day_effects)
        if daily_reason_chart is not None:
            st.plotly_chart(
                daily_reason_chart,
                width="stretch",
                alt="Largest positive and negative reasons for the daily forecast difference",
                config={"displayModeBar": False},
            )
    if model == "CatBoost":
        peak_reason_columns = st.columns(3)
        for index, (column, explanation, effects) in enumerate(
            zip(peak_reason_columns, peak_explanations, peak_reason_effects)
        ):
            with column:
                with st.container(border=True):
                    st.markdown(
                        f"<div class='card-heading'>"
                        f"{hour_label(int(peak_rows.iloc[index]['datetime'].hour))}"
                        f" peak</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<div class='operator-copy'>{explanation}</div>",
                        unsafe_allow_html=True,
                    )
                    figure = reason_figure(effects)
                    if figure is not None:
                        st.plotly_chart(
                            figure,
                            width="stretch",
                            alt=f"Main reasons this {hour_label(int(peak_rows.iloc[index]['datetime'].hour))} hour is above the day's average",
                            config={"displayModeBar": False},
                        )
    else:
        for explanation in peak_explanations:
            with st.container(border=True):
                st.markdown(f"<div class='operator-copy'>{explanation}</div>", unsafe_allow_html=True)
    st.caption("These are model signals, not proven causes.")

    st.markdown("<div class='section-heading'>What to do</div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            "<div class='card-heading'>Rebalance ahead of the busy hours</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='recommendation'>"
            + forecast_recommendation(day, reference_total, reliability_level).replace(
                "\n", "<br>"
            )
            + "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div class='section-heading'>Forecast accuracy</div>", unsafe_allow_html=True)
    with st.container(key="error_cards"):
        error_cards = st.columns(4)
        error_cards[0].metric(
            "Average miss (MAE)",
            f"{current_score['MAE']:.1f}",
            help="Average absolute error per observed hour in the selected window.",
            border=True,
        )
        error_cards[1].metric(
            "Big-miss measure (RMSE)",
            f"{current_score['RMSE']:.1f}",
            help="Larger hourly misses count more strongly in this measure.",
            border=True,
        )
        error_cards[2].metric(
            "Simple baseline",
            f"{baseline_score['MAE']:.1f} MAE · {baseline_score['RMSE']:.1f} RMSE",
            help="Seasonal Profile scores on the exact same selected dates.",
            border=True,
        )
        error_cards[3].metric(
            "Change vs baseline",
            f"{improvement:+.1f}%",
            "lower error" if improvement >= 0 else "higher error",
            help="Paired improvement over the simple baseline on the same window.",
            border=True,
        )
        error_cards[0].caption(
            f"On average, off by about {current_score['MAE']:.0f} bikes per hour."
        )
        error_cards[1].caption("Misses far from the actual count matter more.")
        error_cards[2].caption(
            f"Same window: baseline average miss {baseline_score['MAE']:.1f} per hour."
        )
        error_cards[3].caption("Positive means fewer errors than the baseline.")

    with st.expander("More detail"):
        st.caption(
            "Comparable dates: "
            + ", ".join(f"{value:%b} {value.day}" for value in reference_dates)
            + ". Known holidays and unusually low-demand days are left out."
        )
        st.caption(
            f"Selected-day scores: average miss {selected_day_score['MAE']:.2f} "
            f"rentals/hour, big-miss measure {selected_day_score['RMSE']:.2f}; "
            f"{selected_day_score['rows']} observed hours."
        )
        if validation_error["higher_percent"] is not None:
            difference_direction = (
                "higher" if validation_error["higher_percent"] >= 0 else "lower"
            )
            st.caption(
                f"On unusual practice-period days, average daily error was "
                f"{abs(float(validation_error['higher_percent'])):.1f}% {difference_direction} "
                f"(n={validation_error['unusual_days']}); ordinary days n="
                f"{validation_error['normal_days']}."
            )
        st.caption(
            f"The planning range covered {validation_band['coverage_percent']:.1f}% "
            f"of observed practice-period hours (n={validation_band['observed_rows']}); "
            f"coverage on unusual hours was "
            f"{validation_band['unusual_coverage_percent']:.1f}%."
        )
        st.caption(
            "Known before the forecast: calendar details and observed rental history "
            "through the previous day. Weather is handled using past observations only "
            "when the selected model uses it; tomorrow's weather is unknown."
        )

elif nav == "Compare":
    st.markdown(
        "<div class='hero-title'>Compare forecasts</div>"
        "<div class='hero-reason'>Settings are chosen on the practice period; final-check results are reporting only.</div>",
        unsafe_allow_html=True,
    )
    comparison_view = comparison.copy()
    comparison_view["Choice"] = np.where(
        comparison_view["Selected"], "Selected", "Comparison"
    )
    comparison_view["Usability"] = comparison_view["Forecast-time status"]
    comparison_view["Uses weather"] = np.where(
        comparison_view["Uses weather"], "Yes", "No"
    )
    comparison_view["Leakage-safe"] = np.where(
        comparison_view["Leakage safe"], "Yes", "No"
    )
    comparison_view["Selectable"] = np.where(
        comparison_view["Selectable"], "Yes", "No"
    )
    comparison_view["Model"] = comparison_view["Model"].replace(
        {
            "CatBoost": "Best model (CatBoost)",
            "Seasonal Profile": "Simple baseline (Seasonal Profile)",
            "Same hour last week": "Same time last week",
            "Oracle weather": "Oracle weather (unusable)",
        }
    )
    comparison_view = comparison_view.sort_values(
        ["Selected", "Leakage safe", "Validation MAE"],
        ascending=[False, False, True],
    )[
        [
            "Model",
            "Choice",
            "Usability",
            "Validation MAE",
            "Validation RMSE",
            "Validation WAPE (%)",
            "Test MAE",
            "Test RMSE",
            "Test WAPE (%)",
            "28-day runtime (s)",
            "Uses weather",
            "Leakage-safe",
            "Selectable",
        ]
    ].rename(
        columns={
            "Validation MAE": "Practice average miss (MAE)",
            "Validation RMSE": "Practice big-miss measure (RMSE)",
            "Validation WAPE (%)": "Practice error as % of demand (WAPE)",
            "Test MAE": "Final average miss (MAE)",
            "Test RMSE": "Final big-miss measure (RMSE)",
            "Test WAPE (%)": "Final error as % of demand (WAPE)",
            "28-day runtime (s)": "28-day runtime (s)",
        }
    )
    comparison_view = comparison_view.drop(columns=["Selected", "Leakage safe"], errors="ignore")
    st.dataframe(
        comparison_view.round(2),
        hide_index=True,
        width="stretch",
        alt="Practice and final-check scores, speed, weather use, and which forecast was selected",
        column_config={
            "Practice average miss (MAE)": st.column_config.NumberColumn(
                help="Average hourly error on the practice period; lower is better.",
                format="%.2f",
            ),
            "Practice big-miss measure (RMSE)": st.column_config.NumberColumn(
                help="Gives larger hourly misses extra weight; lower is better.",
                format="%.2f",
            ),
            "Practice error as % of demand (WAPE)": st.column_config.NumberColumn(
                help="Total absolute error divided by total observed rentals.",
                format="%.2f%%",
            ),
            "Final average miss (MAE)": st.column_config.NumberColumn(
                help="Average hourly error on the final-check period; reporting only.",
                format="%.2f",
            ),
            "Final big-miss measure (RMSE)": st.column_config.NumberColumn(
                help="Larger misses count more strongly; final-check reporting only.",
                format="%.2f",
            ),
            "Final error as % of demand (WAPE)": st.column_config.NumberColumn(
                help="Total absolute error divided by total observed rentals.",
                format="%.2f%%",
            ),
            "28-day runtime (s)": st.column_config.NumberColumn(
                help="Measured time to fit and forecast the 28-day window.",
                format="%.2f",
            ),
        },
    )
    selected_row = comparison.loc[comparison["Selected"]].iloc[0]
    fastest_row = comparison.loc[comparison["Leakage safe"]].sort_values(
        "28-day runtime (s)"
    ).iloc[0]
    seasonal_row = comparison.loc[comparison["Model"] == "Seasonal Profile"].iloc[0]
    with st.container(border=True):
        st.markdown("<div class='card-heading'>Why this forecast was chosen</div>", unsafe_allow_html=True)
        st.markdown(
            f"**Accuracy:** {selected_row['Model']} had the lowest usable practice-period "
            f"average miss at {selected_row['Validation MAE']:.2f} rentals/hour."
        )
        st.markdown(
            f"**Speed:** it took {selected_row['28-day runtime (s)']:.2f}s for 28 days; "
            f"the fastest usable choice was {fastest_row['Model']} at "
            f"{fastest_row['28-day runtime (s)']:.2f}s."
        )
        st.markdown(
            f"**Simplicity:** Simple baseline (Seasonal Profile) is easier to inspect "
            f"and ran in {seasonal_row['28-day runtime (s)']:.2f}s, with a practice "
            f"average miss of {seasonal_row['Validation MAE']:.2f}."
        )
    oracle = comparison.loc[comparison["Model"] == "Oracle weather"].iloc[0]
    st.warning(
        "Not usable: uses future weather. Its practice and final-check scores use "
        "observed same-day weather for diagnosis, which is not available when an "
        "operator makes the forecast.",
        title="Oracle weather comparison",
    )
    st.caption(
        f"Oracle final-check average miss was {oracle['Test MAE']:.2f}, but that "
        "score cannot be used to select or operate a forecast."
    )
    st.markdown("<div class='section-heading'>Fine-tuning results</div>", unsafe_allow_html=True)
    st.caption(
        "Each row changes one setting, using practice-period results only. We keep "
        "the simplest setting unless another is better beyond the measured noise "
        "interval. Differences within noise are not treated as a reliable gain."
    )
    factors = list(tuning["factor"].drop_duplicates())
    factor_labels = {
        "Training window": "Training history length",
        "Lag feature set": "Recent demand history",
        "Weather input mode": "Past weather information",
        "CatBoost depth": "Model complexity",
        "CatBoost iterations": "Training passes",
    }
    level_labels = {
        "All lags": "Full rental history",
        "Compact lags": "Shorter rental history",
        "Recent-demand lags": "Recent rental activity",
        "Weekly-profile lags": "Weekly rental pattern",
        "No weather": "No weather",
        "Last observed": "Latest past observation",
        "Trailing week": "Past week",
        "Past climatology": "Past-weather average",
    }
    chart = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=[factor_labels.get(factor, factor) for factor in factors],
        vertical_spacing=0.14,
    )
    for index, factor in enumerate(factors):
        row, column = divmod(index, 2)
        factor_rows = tuning.loc[tuning["factor"] == factor]
        selected_mask = factor_rows["Selected"].astype(bool).to_numpy()
        chart.add_trace(
            go.Scatter(
                x=factor_rows["level"].replace(level_labels).astype(str),
                y=factor_rows["MAE"],
                mode="markers",
                marker={
                    "color": [
                        "#2fb8b0" if selected else "#a6b1ae"
                        for selected in selected_mask
                    ],
                    "size": [16 if selected else 10 for selected in selected_mask],
                    "symbol": ["diamond" if selected else "circle" for selected in selected_mask],
                    "line": {"color": "#0f3d44", "width": 1},
                },
                customdata=factor_rows[
                    [
                        "RMSE",
                        "WAPE (%)",
                        "training_seconds",
                        "MAE difference vs selected",
                        "Paired daily-MAE 95% low",
                        "Paired daily-MAE 95% high",
                        "Noise assessment",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "%{x}<br>Practice average miss (MAE): %{y:.2f}"
                    "<br>Big-miss measure (RMSE): %{customdata[0]:.2f}"
                    "<br>Error as % of demand (WAPE): %{customdata[1]:.2f}%"
                    "<br>Fit and forecast time: %{customdata[2]:.2f}s"
                    "<br>Average-miss change: %{customdata[3]:+.2f}"
                    "<br>Paired 95% interval: %{customdata[4]:+.2f} to %{customdata[5]:+.2f}"
                    "<br>%{customdata[6]}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=row + 1,
            col=column + 1,
        )
        lower = float(factor_rows["MAE"].min())
        upper = float(factor_rows["MAE"].max())
        padding = max((upper - lower) * 0.25, 1.0)
        chart.update_yaxes(
            title_text="Practice average miss (MAE)",
            range=[lower - padding, upper + padding],
            row=row + 1,
            col=column + 1,
        )
        chart.update_xaxes(tickangle=-20, automargin=True, row=row + 1, col=column + 1)
    chart.update_layout(
        height=840,
        margin=dict(l=12, r=12, t=55, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, sans-serif",
            color="#f4f7f5" if theme_mode == "Glass" else "#1c2b2e",
        ),
    )
    st.plotly_chart(
        chart,
        width="stretch",
        alt="Practice-period miss scores by one setting at a time; teal diamonds mark the chosen settings",
        config={"displayModeBar": False},
    )
    for factor in factors:
        friendly_factor = factor_labels.get(factor, factor)
        st.markdown(f"<div class='section-heading'>{friendly_factor}</div>", unsafe_allow_html=True)
        factor_rows = tuning.loc[tuning["factor"] == factor][
            [
                "level",
                "Selected",
                "MAE",
                "MAE difference vs selected",
                "Paired daily-MAE 95% low",
                "Paired daily-MAE 95% high",
                "Noise assessment",
                "RMSE",
                "WAPE (%)",
                "training_seconds",
            ]
        ].copy()
        factor_rows["level"] = factor_rows["level"].replace(level_labels)
        factor_rows["Selected"] = np.where(
            factor_rows["Selected"].astype(bool), "Chosen", ""
        )
        factor_rows.columns = [
            "Setting",
            "Chosen",
            "Practice average miss (MAE)",
            "Change from chosen",
            "Noise interval low",
            "Noise interval high",
            "Difference versus noise",
            "Practice big-miss measure (RMSE)",
            "Practice error as % of demand (WAPE)",
            "Fit time (s)",
        ]
        best_row = tuning.loc[
            (tuning["factor"] == factor) & tuning["Selected"].astype(bool)
        ].iloc[0]
        st.caption(
            f"Chosen: {level_labels.get(str(best_row['level']), str(best_row['level']))}. "
            "No alternative is a clear improvement "
            "beyond the measured noise interval."
        )
        st.dataframe(
            factor_rows.round(3),
            hide_index=True,
            width="stretch",
            alt=f"Practice-period tuning results for {friendly_factor.lower()}",
        )

else:
    st.markdown(
        f"<div class='hero-title'>Explanation check</div>"
        f"<div class='hero-reason'>Selected sidebar date: "
        f"{pd.Timestamp(selected_date):%A, %d %B %Y} · "
        f"{selected_model_label} · "
        f"{'Final check period' if period == 'Final test period' else 'Practice period (used for tuning)'}</div>",
        unsafe_allow_html=True,
    )
    (
        selected_day_text,
        _,
        selected_reference_dates,
        _,
        _,
        _,
    ) = forecast_explanations(
        model,
        period,
        day,
        test_shap if period == "Final test period" else validation_shap,
    )
    with st.container(border=True):
        st.markdown("<div class='card-heading'>Selected-day summary</div>", unsafe_allow_html=True)
        st.markdown(selected_day_text)
    st.caption(
        "The selected date's explanation uses these eight prior, same-weekday, "
        "non-holiday, non-abnormal reference days: "
        + ", ".join(
            f"{reference_date:%b} {reference_date.day}"
            for reference_date in selected_reference_dates
        )
    )

    st.markdown("<div class='section-heading'>Do the reasons hold up?</div>", unsafe_allow_html=True)
    audit = cached_test_group_audit()
    additivity_error = audit["Additivity error (rentals)"].abs()
    maximum_mismatch = float(additivity_error.max())
    mismatch_value = (
        "< 0.000001 rentals"
        if maximum_mismatch < 0.000001
        else f"{maximum_mismatch:.6f} rentals"
    )
    applicable_audit = audit.loc[~audit["identical_to_reference"]].copy()
    direction_agreement = (
        float(
            np.mean(
                np.sign(applicable_audit["Claimed effect (rentals)"])
                == np.sign(applicable_audit["Re-predicted effect (rentals)"])
            )
            * 100
        )
        if not applicable_audit.empty
        else None
    )
    direction_text = (
        f"{direction_agreement:.0f}%"
        if direction_agreement is not None
        else "not measured"
    )
    st.success(
        f"Reasons add to the exact forecast difference. Re-running the model agreed "
        f"with the direction of cited reasons {direction_text} of the time."
    )
    audit_metrics = st.columns(2)
    audit_metrics[0].metric(
        "Explanation mismatch",
        mismatch_value,
        f"{audit['Date'].nunique()} final-check days; top 3 peaks per day",
        help="The reasons add up exactly to the forecast difference.",
        border=True,
    )
    audit_metrics[1].metric(
        "Reason checks",
        f"{len(audit):,}",
        "Only cited reasons; at least 15 rentals",
        help="Each reason is compared with a fresh model prediction.",
        border=True,
    )
    st.caption(
        "Claimed and re-run sizes can differ because the reasons interact with one another."
    )
    group_summary = summarize_group_counterfactuals(
        audit.rename(
            columns={
                "Group": "group",
                "Claimed effect (rentals)": "claimed_effect",
                "Re-predicted effect (rentals)": "repredicted_effect",
            }
        )
    )
    group_summary_view = group_summary.copy()
    for column in ["Sign agreement (%)", "Correlation", "MAE (rentals)"]:
        group_summary_view[column] = group_summary_view[column].map(
            lambda value: (
                "Not applicable"
                if isinstance(value, str) or pd.isna(value)
                else (
                    f"{float(value):.0f}%"
                    if column == "Sign agreement (%)"
                    else f"{float(value):.2f}"
                )
            )
        )
    group_summary_view = group_summary_view.rename(
        columns={
            "Group": "Reason",
            "Sign agreement (%)": "Direction agreed",
            "Correlation": "Size correlation",
            "MAE (rentals)": "Typical size difference (rentals)",
            "Comparisons": "Checks",
            "Not applicable": "Not applicable",
        }
    )
    st.dataframe(
        group_summary_view,
        hide_index=True,
        width="stretch",
        alt="How often cited reasons point in the same direction, and how closely sizes agree",
    )
    with st.expander("All final-check reason comparisons"):
        audit_view = audit.copy()
        audit_view["Re-predicted effect (rentals)"] = audit_view[
            "Re-predicted effect (rentals)"
        ].map(lambda value: "Not applicable" if pd.isna(value) else f"{value:+.2f}")
        audit_view["Group status"] = np.where(
            audit_view["identical_to_reference"], "Not applicable", "Compared"
        )
        audit_view = audit_view.drop(columns=["identical_to_reference"])
        audit_view = audit_view.rename(
            columns={
                "Date": "Date",
                "Hour": "Hour",
                "Group": "Reason",
                "Claimed effect (rentals)": "Text claimed (rentals)",
                "Re-predicted effect (rentals)": "Model re-run (rentals)",
                "Additivity error (rentals)": "Explanation mismatch (rentals)",
            }
        )
        st.dataframe(
            audit_view,
            hide_index=True,
            width="stretch",
            alt="Claimed and re-run reason sizes for each final-check peak",
        )

    st.markdown("<div class='section-heading'>What if we change one reason?</div>", unsafe_allow_html=True)
    if model == "CatBoost":
        peak_rows = day.nlargest(3, "prediction").copy()
        peak_labels = {
            f"{hour_label(int(row['datetime'].hour))} · {row['prediction']:,.0f} rentals":
            row["datetime"]
            for _, row in peak_rows.iterrows()
        }
        selected_peak_label = st.selectbox(
            "Peak hour",
            list(peak_labels),
            key="audit_peak_hour",
        )
        selected_peak = peak_rows.loc[
            peak_rows["datetime"] == peak_labels[selected_peak_label]
        ].iloc[0]
        target_date = pd.Timestamp(selected_date)
        history = explanation_history(
            model,
            period,
            target_date.date().isoformat(),
        )
        history["date"] = history["datetime"].dt.normalize()
        excluded_dates = abnormal_demand_dates(
            raw_history,
            training_history,
            target_date,
        )
        reference_dates = select_reference_dates(
            history,
            target_date,
            excluded_dates=excluded_dates,
        )
        reference_hour = history.loc[
            history["date"].isin(reference_dates)
            & (history["datetime"].dt.hour == selected_peak["datetime"].hour)
        ].sort_values("date")
        selected_shap_values = (
            test_shap if period == "Final test period" else validation_shap
        )
        predictor = (
            catboost_model()
            if period == "Final test period"
            else catboost_validation_model()
        )
        _, claimed_effects = catboost_peak_effects(
            predictor,
            selected_peak,
            reference_hour,
            selected_shap_values,
        )
        model_features = list(predictor.feature_names_)
        cited_effects = cited_driver_effects(claimed_effects)
        if not cited_effects:
            st.info("No reason for this peak is large enough to show on its own.")
        else:
            cited_groups = list(cited_effects)
            default_group = max(
                cited_effects,
                key=lambda group: abs(cited_effects[group]),
            )
            selected_group = st.selectbox(
                "Cited driver group",
                cited_groups,
                index=cited_groups.index(default_group),
                key="audit_driver_group",
            )
            selected_features = pd.DataFrame(
                [selected_peak[model_features].to_dict()]
            )
            claimed_effect = float(claimed_effects[selected_group])
            if selected_group in identical_reference_groups(
                selected_features,
                reference_hour,
                model_features,
            ):
                st.info(
                    f"{selected_group} is not applicable: its selected inputs already "
                    "match the comparable-hour reference."
                )
            else:
                original_prediction, repredicted_effects = counterfactual_group_effects(
                    predictor,
                    selected_features,
                    reference_hour,
                    model_features,
                    groups_to_evaluate=[selected_group],
                )
                repredicted_effect = float(repredicted_effects[selected_group])
                counterfactual_prediction = original_prediction - repredicted_effect
                effect_cards = st.columns(2)
                effect_cards[0].metric(
                    "Text said",
                    f"{claimed_effect:+,.1f} rentals",
                    help="The reason's signed size in the selected-day explanation.",
                    border=True,
                )
                effect_cards[1].metric(
                    "Model re-run said",
                    f"{repredicted_effect:+,.1f} rentals",
                    help="The forecast change after replacing this reason's inputs.",
                    border=True,
                )
                direction = (
                    "agrees"
                    if np.sign(claimed_effect) == np.sign(repredicted_effect)
                    else "disagrees"
                )
                st.write(
                    f"The text claimed {claimed_effect:+,.1f} rentals; re-running "
                    f"the model gave {repredicted_effect:+,.1f} rentals; direction "
                    f"{direction}."
                )
                st.caption(
                    f"Changing only this reason's inputs would give a forecast of "
                    f"{counterfactual_prediction:,.1f} rentals. Effect sizes can "
                    "differ because reasons interact."
                )
    else:
        st.info(
            "The what-if is available for the Best model (CatBoost). Choose it in "
            "the sidebar; the selected date above will stay the same."
        )

    st.markdown("<div class='section-heading'>Known before the forecast</div>", unsafe_allow_html=True)
    st.markdown(
        "• Calendar details and rental counts observed through the previous day.<br>"
        "• Weather: the operational forecasts use no weather measurements; the "
        "reliability check may describe the latest weather already observed.<br>"
        "• Tomorrow's weather is unknown and is never used.",
        unsafe_allow_html=True,
    )
    if st.button(
        "Run future-data safety check",
        key="future_poisoning_test",
        type="primary",
        help="Checks that changing future rentals and weather cannot change forecast-time inputs.",
    ):
        result = future_poisoning_test(raw_history, selected_date)
        st.session_state["future_poisoning_result"] = result
    poisoning_result = st.session_state.get("future_poisoning_result")
    if poisoning_result and poisoning_result["target_date"] == pd.Timestamp(selected_date):
        if poisoning_result["passed"]:
            st.success(
                f"Passed for {pd.Timestamp(selected_date):%Y-%m-%d}: changing future "
                f"rentals and weather left all {poisoning_result['features_checked']} "
                "forecast-time inputs unchanged."
            )
        else:
            st.error(
                "Failed: future data changed forecast-time inputs: "
                + ", ".join(poisoning_result["changed_features"])
            )
