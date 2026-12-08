
import pandas as pd
import numpy as np
import time

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/raw/hour.csv")

df["datetime"] = (
    pd.to_datetime(df["dteday"])
    + pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("datetime").set_index("datetime")

# Create a complete hourly timeline.
# Missing observations remain NaN, not zero.
hourly = df["cnt"].asfreq("h")

# ==========================================
# 2. TRAIN / VALIDATION SPLIT
# ==========================================

validation_start = pd.Timestamp("2012-11-06")
validation_end = pd.Timestamp("2012-12-04")

train_series = hourly[
    hourly.index < validation_start
]

validation_actual = hourly[
    (hourly.index >= validation_start)
    & (hourly.index < validation_end)
]

print("Training observations:", train_series.notna().sum())
print("Validation observations:", validation_actual.notna().sum())

print("\nMissing training observations:", train_series.isna().sum())
print("Missing validation observations:", validation_actual.isna().sum())


# ==========================================
# 3. TRAIN SARIMAX MODEL
# ==========================================

print("\nFitting SARIMAX model...")

start = time.time()

model = SARIMAX(
    train_series,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 0, 24),
    enforce_stationarity=False,
    enforce_invertibility=False
)

fitted_model = model.fit(
    disp=False,
    maxiter=100
)

training_time = time.time() - start

print(f"Training time: {training_time:.2f} seconds")

print(
    "Initial model converged:",
    fitted_model.mle_retvals.get("converged", False)
)


# ==========================================
# 4. ROLLING 24-HOUR FORECAST
# ==========================================

print("\nGenerating rolling 24-hour forecasts...")

predictions = []

current_model = fitted_model

forecast_dates = pd.date_range(
    validation_start,
    validation_end - pd.Timedelta(days=1),
    freq="D"
)

for day_number, target_date in enumerate(forecast_dates, start=1):

    print(
        f"Forecasting day {day_number}/{len(forecast_dates)}: "
        f"{target_date.date()}"
    )

    # Forecast the next 24 hours.
    forecast = current_model.get_forecast(steps=24)

    forecast_values = forecast.predicted_mean.to_numpy()

    forecast_times = pd.date_range(
        start=target_date,
        periods=24,
        freq="h"
    )

    day_predictions = pd.DataFrame({
        "datetime": forecast_times,
        "prediction": forecast_values
    })

    predictions.append(day_predictions)

    # Only after forecasting the day, reveal its actual observations.
    actual_day = hourly.reindex(forecast_times)

    current_model = current_model.append(
        actual_day,
        refit=False
    )


# Combine all daily forecasts.
predictions_df = pd.concat(
    predictions,
    ignore_index=True
)


# ==========================================
# 5. EVALUATION
# ==========================================

print("\nEvaluating predictions...")

comparison = predictions_df.merge(
    validation_actual.rename("cnt").reset_index(),
    on="datetime",
    how="inner"
)

# Remove missing or infinite values.
comparison = comparison.replace(
    [np.inf, -np.inf],
    np.nan
)

comparison = comparison.dropna(
    subset=["cnt", "prediction"]
).copy()

# Demand cannot be negative.
comparison["prediction"] = comparison["prediction"].clip(lower=0)

if comparison.empty:
    raise ValueError(
        "No valid observations available for SARIMAX evaluation."
    )

mae = mean_absolute_error(
    comparison["cnt"],
    comparison["prediction"]
)

rmse = np.sqrt(
    mean_squared_error(
        comparison["cnt"],
        comparison["prediction"]
    )
)


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n========== SARIMAX VALIDATION RESULTS ==========")

print("Forecast days:", len(forecast_dates))
print("Forecast rows generated:", len(predictions_df))
print("Evaluated observations:", len(comparison))

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

print(f"Initial training time: {training_time:.2f} seconds")

converged = fitted_model.mle_retvals.get(
    "converged",
    False
)

print("Model converged:", converged)

if not converged:
    print(
        "\nWARNING: SARIMAX did not converge. "
        "Treat these metrics as provisional."
    )


# ==========================================
# 7. SAVE RESULTS
# ==========================================

predictions_df.to_csv(
    "outputs/sarimax_all_forecasts.csv",
    index=False
)

comparison.to_csv(
    "outputs/sarimax_validation.csv",
    index=False
)

print("\nSaved files:")
print("- outputs/sarimax_all_forecasts.csv")
print("- outputs/sarimax_validation.csv")

print("\nSARIMAX experiment completed!")
