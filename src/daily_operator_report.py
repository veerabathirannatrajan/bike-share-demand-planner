
import pandas as pd
import numpy as np

from catboost import CatBoostRegressor

from forecasting import FEATURES, FEATURE_NAMES


# =====================================
# 1. LOAD MODEL AND DATA
# =====================================

validation = pd.read_csv(
    "data/processed/validation_features.csv"
)

train_raw = pd.read_csv(
    "data/raw/hour.csv"
)

shap_df = pd.read_csv(
    "outputs/catboost_shap_values.csv"
)

model = CatBoostRegressor()
model.load_model("models/catboost_model.cbm")

# =====================================
# 2. CALCULATE HISTORICAL TYPICAL DAY
# =====================================

train_raw["datetime"] = (
    pd.to_datetime(train_raw["dteday"])
    + pd.to_timedelta(train_raw["hr"], unit="h")
)

train_raw["date"] = train_raw["datetime"].dt.date

# Count observed hours and total demand per day.
historical_daily = train_raw.groupby("date").agg(
    daily_demand=("cnt", "sum"),
    available_hours=("cnt", "count"),
    weekday=("datetime", lambda x: x.iloc[0].day_of_week)
).reset_index()

# Only complete historical days are used.
complete_historical_days = historical_daily[
    historical_daily["available_hours"] == 24
].copy()

# Average demand for each weekday.
weekday_averages = (
    complete_historical_days
    .groupby("weekday")["daily_demand"]
    .mean()
    .to_dict()
)

print("Historical weekday averages calculated.")
print(weekday_averages)


# =====================================
# 3. GENERATE HOURLY PREDICTIONS
# =====================================

report = validation[["datetime", "cnt"]].copy()

report["prediction"] = model.predict(
    validation[FEATURES]
)

report["datetime"] = pd.to_datetime(report["datetime"])

report["date"] = report["datetime"].dt.date
report["hour"] = report["datetime"].dt.hour
report["weekday"] = report["datetime"].dt.day_of_week

# =====================================
# 4. DAILY DEMAND SUMMARY
# =====================================

daily = report.groupby("date").agg(
    predicted_demand=("prediction", "sum"),
    actual_demand=("cnt", "sum"),
    available_hours=("cnt", "count"),
    weekday=("weekday", "first")
).reset_index()

daily["coverage"] = (
    daily["available_hours"] / 24 * 100
).round(1)

daily["typical_weekday_demand"] = (
    daily["weekday"].map(weekday_averages)
)

# Actual daily total is valid only for complete days.
daily["actual_demand"] = daily["actual_demand"].where(
    daily["available_hours"] == 24,
    np.nan
)

daily["forecast_difference"] = (
    daily["predicted_demand"]
    - daily["typical_weekday_demand"]
)

daily["forecast_difference_pct"] = (
    daily["forecast_difference"]
    / daily["typical_weekday_demand"]
    * 100
).round(1)


# =====================================
# 5. OPERATOR RECOMMENDATIONS
# =====================================

def make_recommendation(row):

    typical = row["typical_weekday_demand"]

    if pd.isna(typical) or typical == 0:
        return "Insufficient historical comparison data."

    difference = row["forecast_difference_pct"]

    # Simple 20% deviation threshold.
    if difference >= 20:
        return (
            "Forecast is substantially above the "
            "typical demand for this weekday. "
            "Consider preparing additional capacity."
        )

    elif difference <= -20:
        return (
            "Forecast is substantially below the "
            "typical demand for this weekday. "
            "Consider a lower-demand operating plan."
        )

    return (
        "Forecast is relatively close to typical "
        "demand for this weekday."
    )


daily["recommendation"] = daily.apply(
    make_recommendation,
    axis=1
)

daily["status"] = np.where(
    daily["available_hours"] == 24,
    "Complete day",
    "Incomplete actual data"
)


# =====================================
# 6. TOP THREE PEAK HOURS
# =====================================

peak_rows = []

for date, group in report.groupby("date"):

    top_hours = group.nlargest(
        3,
        "prediction"
    )

    for _, row in top_hours.iterrows():

        shap_match = shap_df[
            shap_df["datetime"] == str(row["datetime"])
        ]

        if shap_match.empty:
            continue

        shap_row = shap_match.iloc[0]

        contributions = []

        for feature in FEATURES:

            value = shap_row[f"shap_{feature}"]

            contributions.append({
                "reason": FEATURE_NAMES[feature],
                "contribution": value
            })

        contributions = sorted(
            contributions,
            key=lambda x: abs(x["contribution"]),
            reverse=True
        )

        reasons = []

        for item in contributions[:3]:

            direction = (
                "increased"
                if item["contribution"] > 0
                else "decreased"
            )

            reasons.append(
                f"{item['reason']} {direction} "
                f"predicted demand by "
                f"{abs(item['contribution']):.2f} bikes"
            )

        peak_rows.append({
            "date": str(date),
            "peak_hour": f"{int(row['hour']):02d}:00",
            "predicted_demand": round(
                row["prediction"], 2
            ),
            "reason_1": reasons[0],
            "reason_2": reasons[1],
            "reason_3": reasons[2]
        })


peaks = pd.DataFrame(peak_rows)


# =====================================
# 7. DISPLAY RESULTS
# =====================================

print("\nDAILY OPERATOR SUMMARY")
print("======================")

display_columns = [
    "date",
    "predicted_demand",
    "actual_demand",
    "typical_weekday_demand",
    "forecast_difference_pct",
    "coverage",
    "status",
    "recommendation"
]

print(
    daily[display_columns]
    .head(10)
    .round(2)
    .to_string(index=False)
)

print("\nTOP THREE PEAK HOURS")
print("====================")

print(
    peaks.head(9).to_string(index=False)
)


# =====================================
# 8. SAVE REPORTS
# =====================================

daily.to_csv(
    "outputs/daily_operator_summary.csv",
    index=False
)

peaks.to_csv(
    "outputs/daily_peak_explanations.csv",
    index=False
)

print("\nReports saved successfully!")
print("- outputs/daily_operator_summary.csv")
print("- outputs/daily_peak_explanations.csv")
