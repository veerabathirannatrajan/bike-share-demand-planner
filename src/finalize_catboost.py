
import pandas as pd
import numpy as np
import time

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from forecasting import FEATURES

train = pd.read_csv("data/processed/train_features.csv")
validation = pd.read_csv("data/processed/validation_features.csv")
baseline = pd.read_csv("outputs/baseline_validation.csv")

model = CatBoostRegressor(
    iterations=600,
    depth=6,
    learning_rate=0.10,
    loss_function="RMSE",
    verbose=False,
    task_type="CPU",
    thread_count=-1,
    random_seed=42
)

print("Training selected CatBoost model...")

start = time.time()
model.fit(train[FEATURES], train["cnt"])
print(f"Training time: {time.time() - start:.2f} seconds")

predictions = model.predict(validation[FEATURES])

comparison = validation[["datetime", "cnt"]].copy()
comparison["prediction"] = predictions

# Compare only hours where the baseline has a prediction.
common = comparison.merge(
    baseline[["datetime"]],
    on="datetime",
    how="inner"
)

mae = mean_absolute_error(common["cnt"], common["prediction"])
rmse = np.sqrt(mean_squared_error(common["cnt"], common["prediction"]))

print("\nFINAL FAIR VALIDATION COMPARISON")
print("--------------------------------")
print("Common observations:", len(common))
print(f"Seasonal naive MAE: 81.35")
print(f"Tuned CatBoost MAE: {mae:.2f}")
print(f"Seasonal naive RMSE: 127.82")
print(f"Tuned CatBoost RMSE: {rmse:.2f}")

model.save_model("models/catboost_model.cbm")

comparison.to_csv(
    "outputs/catboost_validation.csv",
    index=False
)

print("\nSelected model and validation predictions saved!")
