
import pandas as pd
import numpy as np
import time
from pathlib import Path

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from forecasting import FEATURES

# Load datasets
train = pd.read_csv("data/processed/train_features.csv")
validation = pd.read_csv("data/processed/validation_features.csv")

# Features used by the model
TARGET = "cnt"

X_train = train[FEATURES]
y_train = train[TARGET]

X_val = validation[FEATURES]
y_val = validation[TARGET]

# Create model
model = CatBoostRegressor(
    iterations=900,
    depth=6,
    learning_rate=0.04,
    l2_leaf_reg=10,
    loss_function="RMSE",
    verbose=100,
    task_type="CPU",
    thread_count=-1,
    random_seed=42
)

# Train
print("Training CatBoost...")

start = time.time()

model.fit(
    X_train,
    y_train,
    eval_set=(X_val, y_val),
    verbose=100
)

training_time = time.time() - start

# Predict validation data
start = time.time()

predictions = model.predict(X_val)

prediction_time = time.time() - start

# Evaluation
mae = mean_absolute_error(y_val, predictions)

rmse = np.sqrt(
    mean_squared_error(y_val, predictions)
)

print("\nCATBOOST VALIDATION RESULTS")
print("---------------------------")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"Training time: {training_time:.2f} seconds")
print(f"Prediction time: {prediction_time:.2f} seconds")

# Compare on the same observations as baseline
baseline = pd.read_csv("outputs/baseline_validation.csv")

comparison = validation[["datetime", "cnt"]].copy()
comparison["prediction"] = predictions

common = comparison.merge(
    baseline[["datetime"]],
    on="datetime",
    how="inner"
)

common_mae = mean_absolute_error(
    common["cnt"],
    common["prediction"]
)

common_rmse = np.sqrt(
    mean_squared_error(
        common["cnt"],
        common["prediction"]
    )
)

print("\nFAIR COMPARISON ON COMMON HOURS")
print(f"CatBoost MAE: {common_mae:.2f}")
print(f"CatBoost RMSE: {common_rmse:.2f}")

# Save model
Path("models").mkdir(exist_ok=True)

model.save_model("models/catboost_model.cbm")

# Save predictions
comparison.to_csv(
    "outputs/catboost_validation.csv",
    index=False
)

print("\nModel and predictions saved successfully!")
