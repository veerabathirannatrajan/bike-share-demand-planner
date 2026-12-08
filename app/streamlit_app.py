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
    forecast_time_signals,
    reliability_badge,
    validation_band_report,
    validation_error_evidence,
)
from recommendations import forecast_recommendation  # noqa: E402

st.set_page_config(page_title="Bike-Share Demand Planner", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    .stApp { background: #eef0f2; color: #22272b; }
    header[data-testid="stHeader"] { background: rgba(238,240,242,.96); }
    footer { visibility: hidden; }
    [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { color: #30373c !important; }
    [data-testid="stCaptionContainer"] p { color: #596168 !important; }
    .block-container { max-width: 1500px; padding: 1.2rem 2rem 2.5rem; }
    [data-testid="stSidebar"] { background: #e4e7e9; border-right: 1px solid #6f767b; }
    [data-testid="stSidebar"] * { color: #252a2e !important; }
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] label p { color: #252a2e !important; }
    [data-testid="stVerticalBlockBorderWrapper"], .glass { background: rgba(255,255,255,.82); border: 1px solid #737a80; border-radius: 14px; box-shadow: 0 8px 24px rgba(52,58,63,.10); }
    [data-testid="stVerticalBlockBorderWrapper"] { padding: .85rem; }
    [data-testid="stMetric"] { background: #f9fafb; border: 1px solid #8a9196; border-radius: 12px; padding: .8rem 1rem; box-shadow: 0 4px 12px rgba(40,45,50,.07); }
    [data-testid="stMetricLabel"] { color: #596168 !important; font-size: .78rem; }
    [data-testid="stMetricValue"] { color: #20262a !important; font-size: 1.75rem; }
    [data-testid="stMetricDelta"] { color: #245b4d !important; background: #e3f1ec !important; border-radius: 999px; padding: .1rem .45rem; }
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background: #fff; border: 1px solid #8a9196; border-radius: 12px; padding: .25rem; }
    .brand { text-align: center; padding: .25rem .2rem .9rem; border-bottom: 1px solid #9aa0a5; margin-bottom: .8rem; }
    .brand h1 { font-size: 1.45rem; line-height: 1.05; color: #252a2e; margin: .2rem 0; letter-spacing: -.04em; }
    .brand p { color: #697177; font-size: .78rem; margin: 0; }
    .page-title { color: #22272b; font-size: 2rem; line-height: 1; font-weight: 700; letter-spacing: -.04em; margin: .2rem 0 .35rem; }
    .page-subtitle { color: #626a70; font-size: .9rem; margin-bottom: 1rem; }
    .section-title { color: #252a2e; font-size: 1.05rem; font-weight: 700; margin: .25rem 0 .5rem; }
    .card-text { color: #394147; line-height: 1.45; font-size: .92rem; }
    .recommendation { background: #e5f1ed; border: 1px solid #557f72; border-radius: 10px; padding: .8rem; color: #24483d; font-weight: 650; }
    .stTabs [data-baseweb="tab-list"] { gap: .25rem; background: #dde1e4; border: 1px solid #858c91; border-radius: 10px; padding: .2rem; }
    .stTabs [data-baseweb="tab"] { color: #4c555b; border-radius: 8px; padding: .45rem 1rem; }
    .stTabs [aria-selected="true"] { background: #fff; color: #20262a; }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { background: #fff !important; border-color: #7d858b; border-radius: 8px; color: #20262a !important; }
    div[data-baseweb="select"] > div > div, div[data-baseweb="select"] [role="combobox"] { background: #fff !important; color: #20262a !important; }
    div[data-baseweb="select"] span, div[data-baseweb="select"] input, div[data-baseweb="select"] svg { color: #20262a !important; fill: #20262a !important; }
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] [role="combobox"] { background: #ffffff !important; color: #20262a !important; }
    [data-testid="stSelectbox"] [data-baseweb="select"] * { color: #20262a !important; }
    [data-testid="stSelectbox"] [data-baseweb="select"] input { color: #20262a !important; -webkit-text-fill-color: #20262a !important; }
    [data-testid="stDateInput"],
    [data-testid="stDateInput"] > div,
    [data-testid="stDateInput"] [data-baseweb="input"],
    [data-testid="stDateInput"] [data-baseweb="input"] > div,
    [data-testid="stDateInput"] [data-baseweb="input"] > div > div { background: #f2f4f5 !important; background-color: #f2f4f5 !important; border-radius: 8px !important; }
    [data-testid="stDateInput"] [data-baseweb="input"] { border: 1px solid #7d858b !important; box-shadow: none !important; }
    [data-testid="stDateInput"] input,
    [data-testid="stDateInput"] input[type="text"] { background: transparent !important; background-color: transparent !important; color: #20262a !important; -webkit-text-fill-color: #20262a !important; caret-color: #20262a !important; }
    [data-testid="stDateInput"] button { background: transparent !important; color: #20262a !important; }
    [data-testid="stDateInput"] button svg { color: #20262a !important; fill: #20262a !important; }
    [data-testid="stDateInput"] [data-baseweb="input"]:focus-within,
    [data-testid="stDateInput"] [data-baseweb="input"]:focus-within > div { background: #ffffff !important; background-color: #ffffff !important; }
    [data-testid="stSidebar"] div[data-baseweb="select"] > div, [data-testid="stSidebar"] div[data-baseweb="select"] > div > div, [data-testid="stSidebar"] div[data-baseweb="select"] [role="combobox"] { background: #fff !important; color: #20262a !important; }
    [data-testid="stSidebar"] div[data-baseweb="select"] * { color: #20262a !important; }
    div[role="radiogroup"] { background: #fff; border: 1px solid #7d858b; border-radius: 10px; padding: .25rem .45rem; }
    div[role="radiogroup"] label, div[role="radiogroup"] label p { color: #20262a !important; }
    .stSlider [data-baseweb="slider"] div { background: #4f766c; }
    </style>
    """,
    unsafe_allow_html=True,
)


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
def cached_validation_band(model_name: str) -> dict[str, float | int]:
    return validation_band_report(frame_for(model_name, "Validation period"), raw_history)


@st.cache_data
def cached_validation_error_evidence(model_name: str) -> dict[str, float | int | None]:
    return validation_error_evidence(frame_for(model_name, "Validation period"), raw_history)


@st.cache_data
def cached_forecast_signals(target_date: str) -> dict[str, float | int | bool | None]:
    return forecast_time_signals(raw_history, target_date)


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
        reference_dates = select_reference_dates(history, target)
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
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.6)",
        font=dict(color="#30373c"), margin=dict(l=8, r=8, t=20, b=8), hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0, font=dict(color="#30373c")),
        xaxis=dict(gridcolor="#d8dcdf", zeroline=False, tickfont=dict(color="#30373c")), yaxis=dict(gridcolor="#d8dcdf", zeroline=False, tickfont=dict(color="#30373c")),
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


def forecast_explanations(
    model_name: str,
    period: str,
    day: pd.DataFrame,
    shap_values: pd.DataFrame,
) -> tuple[str, list[str], list[pd.Timestamp], float]:
    target_date = pd.Timestamp(day["datetime"].iloc[0]).normalize()
    history = explanation_history(model_name, period, target_date.date().isoformat())
    history["date"] = history["datetime"].dt.normalize()
    reference_dates = select_reference_dates(history, target_date)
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
    for _, peak in day.nlargest(3, "prediction").iterrows():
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
            peak_texts.append(
                grouped_peak_paragraph(
                    label,
                    float(peak["prediction"]),
                    reference_prediction,
                    effects,
                    target_date=target_date,
                    reference_dates=reference_dates,
                )
            )
        else:
            peak_texts.append(
                direct_model_peak_paragraph(
                    model_name,
                    label,
                    float(peak["prediction"]),
                    reference_prediction,
                )
            )
    return daily_text, peak_texts, reference_dates, reference_total


with st.sidebar:
    st.markdown("<div class='brand'><h1>Bike-Share<br>Demand Planner</h1><p>Hourly planning view</p></div>", unsafe_allow_html=True)
    period = st.radio(
        "Window",
        ["Final test period", "Validation period"],
        index=0,
        key="forecast_window",
    )
    model = st.radio("Model", ["CatBoost", "Seasonal Profile", "SARIMAX"], index=0)
    current = frame_for(model, period)
    date_values = sorted(current["date"].dt.date.unique())
    selected_date = st.date_input(
        "Date",
        value=date_values[0],
        min_value=date_values[0],
        max_value=date_values[-1],
        format="DD/MM/YYYY",
    )
    show_range = st.checkbox("Show planning range", value=True)
    st.divider()
    if ASSET.exists():
        st.iframe(
            f"""
            <html>
            <head>
              <style>
                html, body {{ margin: 0; width: 100%; height: 185px; overflow: hidden; }}
                model-viewer {{ display: block; width: 100%; height: 185px; background: #d8dcde; border: 1px solid #737a80; border-radius: 12px; box-sizing: border-box; }}
              </style>
              <script type="module" src="https://unpkg.com/@google/model-viewer@4.0.0/dist/model-viewer.min.js"></script>
            </head>
            <body>
              <model-viewer src="data:model/gltf-binary;base64,{load_glb()}" camera-controls auto-rotate rotation-per-second="7deg" shadow-intensity=".5" exposure=".95"></model-viewer>
            </body>
            </html>
            """,
            height=185,
            alt="Interactive 3D model of the bike-share fleet",
        )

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
    st.markdown(f"<div class='page-title'>{pd.Timestamp(selected_date):%A, %d %B %Y}</div><div class='page-subtitle'>{model} | {period}</div>", unsafe_allow_html=True)
    day_explanation, peak_explanations, reference_dates, reference_total = forecast_explanations(
        model,
        period,
        day,
        test_shap if period == "Final test period" else validation_shap,
    )
    st.write(day_explanation)
    st.caption(
        "Reference days: "
        + ", ".join(f"{date:%b} {date.day}" for date in reference_dates)
    )
    with st.container(border=True):
        badge_color = {"High": "green", "Medium": "yellow", "Low": "red"}[reliability_level]
        st.badge(f"{reliability_level} reliability", color=badge_color)
        for reason in reliability_reasons:
            st.write(f"- {reason}")
        if validation_error["higher_percent"] is not None:
            error_direction = (
                "higher"
                if float(validation_error["higher_percent"]) >= 0
                else "lower"
            )
            st.caption(
                f"On unusual validation days, daily MAE was "
                f"{abs(float(validation_error['higher_percent'])):.1f}% {error_direction} "
                f"than on high-reliability days (n={validation_error['unusual_days']} "
                f"unusual days; n={validation_error['normal_days']} comparison days)."
            )
        else:
            st.caption(
                f"Validation does not have enough flagged and comparison days to estimate "
                f"an error difference (n={validation_error['unusual_days']} unusual days; "
                f"n={validation_error['normal_days']} comparison days)."
            )
        st.caption("Tomorrow's weather is unknown; no forecast-day observed weather is used.")
        st.caption(
            f"Validation planning-band coverage: {validation_band['coverage_percent']:.1f}% "
            f"overall (n={validation_band['observed_rows']} hours), "
            f"{validation_band['unusual_coverage_percent']:.1f}% on unusual days."
        )
    cards = st.columns(4)
    comparison_delta = (
        f"{abs(improvement):.1f}% lower than baseline"
        if improvement >= 0
        else f"{abs(improvement):.1f}% higher than baseline"
    )
    cards[0].metric(
        "MAE (selected window)",
        f"{current_score['MAE']:.1f}",
        comparison_delta,
    )
    cards[1].metric("RMSE (selected window)", f"{current_score['RMSE']:.1f}", "rentals/hour")
    cards[2].metric(
        "Baseline MAE / RMSE",
        f"{baseline_score['MAE']:.1f} / {baseline_score['RMSE']:.1f}",
        "Seasonal Profile, same window",
    )
    cards[3].metric(
        "Selected day MAE / RMSE",
        f"{selected_day_score['MAE']:.1f} / {selected_day_score['RMSE']:.1f}",
        f"n={selected_day_score['rows']} scored hours",
    )

    chart_col, peak_col = st.columns([1.55, 1])
    with chart_col:
        st.markdown("<div class='section-title'>Predicted vs actual</div>", unsafe_allow_html=True)
        fig = go.Figure()
        if show_range:
            fig.add_trace(go.Scatter(x=day["datetime"], y=np.maximum(0, day["prediction"] - interval), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=day["datetime"], y=day["prediction"] + interval, mode="lines", fill="tonexty", fillcolor="rgba(79,118,108,.16)", line=dict(width=0), name="Planning range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=day["datetime"], y=day["prediction"], mode="lines+markers", name="Predicted", line=dict(color="#42665d", width=3), marker=dict(size=6)))
        fig.add_trace(go.Scatter(x=day["datetime"], y=day["cnt"].where(day["actual_available"], np.nan), mode="lines+markers", name="Actual", line=dict(color="#252a2e", width=2, dash="dot"), marker=dict(size=5)))
        chart_layout(fig)
        st.plotly_chart(
            fig,
            width="stretch",
            alt="Hourly rental actuals compared with forecast and planning range",
            config={"displayModeBar": False},
        )
    with peak_col:
        st.markdown("<div class='section-title'>Top 3 peak hours</div>", unsafe_allow_html=True)
        peaks = day.nlargest(3, "prediction")[["datetime", "prediction"]].copy()
        peaks["Hour"] = peaks["datetime"].dt.hour.map(hour_label)
        peaks["Expected rentals"] = peaks["prediction"].round(0).astype(int)
        peaks["Range"] = [f"{max(0, int(v-interval)):,} - {int(v+interval):,}" for v in peaks["prediction"]]
        st.dataframe(
            peaks[["Hour", "Expected rentals", "Range"]],
            hide_index=True,
            width="stretch",
            alt="Top three forecast peaks with expected rentals and planning ranges",
        )

    bottom_left, bottom_mid = st.columns([1.35, 1])
    with bottom_left:
        st.markdown("<div class='section-title'>Why this forecast</div>", unsafe_allow_html=True)
        for explanation in peak_explanations:
            st.write(explanation)
        if model == "CatBoost":
            st.caption(
                "SHAP describes raw model output before nonnegative clipping; "
                "attributions are not causal."
            )
    with bottom_mid:
        st.markdown("<div class='section-title'>Recommendation</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='recommendation'>"
            + forecast_recommendation(day, reference_total, reliability_level)
            + "</div>",
            unsafe_allow_html=True,
        )

elif nav == "Compare":
    st.markdown(
        "<div class='page-title'>Model comparison</div>"
        "<div class='page-subtitle'>Validation-selected models; final test metrics are reporting only</div>",
        unsafe_allow_html=True,
    )
    comparison_view = comparison[
        [
            "Model",
            "Selected",
            "Selectable",
            "Forecast-time status",
            "Validation MAE",
            "Validation RMSE",
            "Validation WAPE (%)",
            "Test MAE",
            "Test RMSE",
            "Test WAPE (%)",
            "28-day runtime (s)",
            "Uses weather",
            "Leakage safe",
            "Settings",
            "Selection justification",
        ]
    ].sort_values(
        ["Selected", "Leakage safe", "Validation MAE"],
        ascending=[False, False, True],
    )
    st.dataframe(
        comparison_view.round(2),
        hide_index=True,
        width="stretch",
        alt="Validation and test model scores, runtime, forecast-time usability, and selection",
    )
    selected_row = comparison.loc[comparison["Selected"]].iloc[0]
    fastest_row = comparison.loc[comparison["Leakage safe"]].sort_values(
        "28-day runtime (s)"
    ).iloc[0]
    seasonal_row = comparison.loc[comparison["Model"] == "Seasonal Profile"].iloc[0]
    st.markdown("<div class='section-title'>Why CatBoost remains selected</div>", unsafe_allow_html=True)
    st.write(
        f"Accuracy: CatBoost had the lowest leakage-safe validation MAE "
        f"({selected_row['Validation MAE']:.2f} rentals/hour). "
        f"Speed: its 28-day runtime was {selected_row['28-day runtime (s)']:.2f}s; "
        f"the fastest leakage-safe option was {fastest_row['Model']} at "
        f"{fastest_row['28-day runtime (s)']:.2f}s. "
        f"Simplicity: Seasonal Profile is easier to inspect and ran in "
        f"{seasonal_row['28-day runtime (s)']:.2f}s, but had validation MAE "
        f"{seasonal_row['Validation MAE']:.2f}."
    )
    st.markdown("<div class='section-title'>CatBoost tuning</div>", unsafe_allow_html=True)
    st.caption(
        "The production setting is held fixed at full history, all lags, no weather, "
        "depth 8, and 900 iterations. Each row changes one factor. A difference is "
        "marked within noise when the paired 95% bootstrap interval for daily-MAE "
        "change across validation days includes zero."
    )
    factors = list(tuning["factor"].drop_duplicates())
    chart = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=factors,
        vertical_spacing=0.14,
    )
    for index, factor in enumerate(factors):
        row, column = divmod(index, 2)
        factor_rows = tuning.loc[tuning["factor"] == factor]
        selected_mask = factor_rows["Selected"].astype(bool).to_numpy()
        chart.add_trace(
            go.Scatter(
                x=factor_rows["level"],
                y=factor_rows["MAE"],
                mode="markers",
                marker={
                    "color": [
                        "#42665d" if selected else "#9aa3a8"
                        for selected in selected_mask
                    ],
                    "size": [16 if selected else 10 for selected in selected_mask],
                    "symbol": ["diamond" if selected else "circle" for selected in selected_mask],
                    "line": {"color": "#252a2e", "width": 1},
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
                    "%{x}<br>Validation MAE: %{y:.2f}"
                    "<br>RMSE: %{customdata[0]:.2f}"
                    "<br>WAPE: %{customdata[1]:.2f}%"
                    "<br>Fit and forecast time: %{customdata[2]:.2f}s"
                    "<br>MAE difference: %{customdata[3]:+.2f}"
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
            title_text="Validation MAE",
            range=[lower - padding, upper + padding],
            row=row + 1,
            col=column + 1,
        )
        chart.update_xaxes(tickangle=-20, automargin=True, row=row + 1, col=column + 1)
    chart.update_layout(
        height=840,
        margin=dict(l=12, r=12, t=55, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,.6)",
        font=dict(color="#30373c"),
    )
    st.plotly_chart(
        chart,
        width="stretch",
        alt="Zoomed validation MAE dot plots by one-factor setting; diamonds mark fixed production settings",
        config={"displayModeBar": False},
    )
    for factor in factors:
        st.markdown(f"<div class='section-title'>{factor}</div>", unsafe_allow_html=True)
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
        factor_rows.columns = [
            "Setting",
            "Selected",
            "Validation MAE",
            "MAE delta",
            "95% low",
            "95% high",
            "Noise",
            "Validation RMSE",
            "Validation WAPE (%)",
            "Runtime (s)",
        ]
        st.dataframe(
            factor_rows.round(3),
            hide_index=True,
            width="stretch",
            alt=f"Validation-only tuning results for {factor.lower()}",
        )

else:
    st.markdown(
        f"<div class='page-title'>Explanation check</div>"
        f"<div class='page-subtitle'>Selected sidebar date: "
        f"{pd.Timestamp(selected_date):%A, %d %B %Y} · {model} · {period}</div>",
        unsafe_allow_html=True,
    )
    selected_day_text, _, selected_reference_dates, _ = forecast_explanations(
        model,
        period,
        day,
        test_shap if period == "Final test period" else validation_shap,
    )
    st.write(selected_day_text)
    st.caption(
        "The selected date's explanation uses these eight prior, same-weekday, "
        "non-holiday reference days: "
        + ", ".join(
            f"{reference_date:%b} {reference_date.day}"
            for reference_date in selected_reference_dates
        )
    )

    st.markdown("<div class='section-title'>Additivity and counterfactual checks</div>", unsafe_allow_html=True)
    audit = cached_test_group_audit()
    additivity_error = audit["Additivity error (rentals)"].abs()
    maximum_mismatch = float(additivity_error.max())
    mismatch_value = (
        "< 0.000001 rentals"
        if maximum_mismatch < 0.000001
        else f"{maximum_mismatch:.6f} rentals"
    )
    audit_metrics = st.columns(2)
    audit_metrics[0].metric(
        "Explanation mismatch",
        mismatch_value,
        f"{audit['Date'].nunique()} test days, top three peaks",
    )
    audit_metrics[1].metric(
        "Counterfactual comparisons",
        f"{len(audit):,}",
        "Cited drivers only; effects of at least 15 rentals",
    )
    st.caption("Reasons add up exactly to the forecast difference.")
    st.caption(
        "Each counterfactual changes one operator-facing driver group to its mean "
        "values at the eight comparable hours, then re-predicts. Claimed and "
        "re-predicted sizes can differ because drivers interact."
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
                else f"{float(value):.3f}"
            )
        )
    st.dataframe(
        group_summary_view,
        hide_index=True,
        width="stretch",
        alt="Counterfactual agreement and error on cited drivers, with identical-reference groups marked not applicable",
    )
    with st.expander("All test-day claimed and re-predicted effects"):
        audit_view = audit.copy()
        audit_view["Group status"] = np.where(
            audit_view["identical_to_reference"],
            "Not applicable",
            "Cited",
        )
        audit_view["Re-predicted effect (rentals)"] = audit_view[
            "Re-predicted effect (rentals)"
        ].map(lambda value: "Not applicable" if pd.isna(value) else f"{value:+.2f}")
        audit_view = audit_view.drop(columns=["identical_to_reference"])
        st.dataframe(
            audit_view,
            hide_index=True,
            width="stretch",
            alt="Cited driver effects for each test-day peak; identical inputs are not applicable",
        )

    st.markdown("<div class='section-title'>What-if for the selected date</div>", unsafe_allow_html=True)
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
        reference_dates = select_reference_dates(history, target_date)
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
            st.info("No driver for this peak reaches the 15-rental citation threshold.")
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
                    "Claimed effect",
                    f"{claimed_effect:+,.1f} rentals",
                )
                effect_cards[1].metric(
                    "Re-predicted effect",
                    f"{repredicted_effect:+,.1f} rentals",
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
                    f"Replacing only this group's inputs would give a forecast of "
                    f"{counterfactual_prediction:,.1f} rentals. Effect sizes can "
                    "differ because model drivers interact."
                )
    else:
        st.info(
            "Driver-group what-if checks require CatBoost's feature inputs and SHAP "
            "attributions. Choose CatBoost in the sidebar to run this what-if; the "
            "selected date above still follows the sidebar."
        )

    st.markdown("<div class='section-title'>Forecast-time inputs and leakage test</div>", unsafe_allow_html=True)
    weather_inputs = (
        "CatBoost includes only lagged weather observations from before the forecast "
        "day; the reliability signal also uses the latest observed weather."
        if model == "CatBoost" and "latest_observed_weather" in catboost_model().feature_names_
        else "Weather is not a forecast input; the latest already observed weather "
        "is used only as a reliability signal."
    )
    st.write(
        "Forecasts use known calendar information and rental counts observed through "
        f"the previous day. {weather_inputs} The target day's weather is unknown "
        "and is never used."
    )
    if st.button("Run future-poisoning leakage test", key="future_poisoning_test"):
        result = future_poisoning_test(raw_history, selected_date)
        st.session_state["future_poisoning_result"] = result
    poisoning_result = st.session_state.get("future_poisoning_result")
    if poisoning_result and poisoning_result["target_date"] == pd.Timestamp(selected_date):
        if poisoning_result["passed"]:
            st.success(
                f"Passed for {pd.Timestamp(selected_date):%Y-%m-%d}: poisoning all "
                f"future rental counts and weather left all "
                f"{poisoning_result['features_checked']} forecast inputs unchanged."
            )
        else:
            st.error(
                "Failed: future poisoning changed forecast inputs: "
                + ", ".join(poisoning_result["changed_features"])
            )
