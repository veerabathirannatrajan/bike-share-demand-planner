
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load validation dataset
df = pd.read_csv(
    "data/processed/validation_features.csv"
)

# Previous week's same-hour demand
df["prediction"] = df["lag_168"]

# Missing historical observations cannot be
# used for an exact seasonal-naive prediction.
valid = df.dropna(
    subset=["prediction", "cnt"]
).copy()

actual = valid["cnt"]
predicted = valid["prediction"]

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))

print("\nSEASONAL NAIVE BASELINE RESULTS")
print("--------------------------------")
print("Validation observations:", len(valid))
print("Unavailable predictions:", len(df) - len(valid))
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

# Save predictions
valid[
    ["datetime", "cnt", "prediction"]
].to_csv(
    "outputs/baseline_validation.csv",
    index=False
)

print("\nBaseline predictions saved!")
