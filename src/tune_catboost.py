
import pandas as pd
import numpy as np
import time

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from forecasting import FEATURES

train = pd.read_csv("data/processed/train_features.csv")
validation = pd.read_csv("data/processed/validation_features.csv")

X_train = train[FEATURES]
y_train = train["cnt"]

X_val = validation[FEATURES]
y_val = validation["cnt"]

experiments = [
    {"depth": 5, "iterations": 700, "learning_rate": 0.05, "l2_leaf_reg": 8},
    {"depth": 6, "iterations": 900, "learning_rate": 0.04, "l2_leaf_reg": 10},
    {"depth": 6, "iterations": 1100, "learning_rate": 0.03, "l2_leaf_reg": 10},
    {"depth": 7, "iterations": 900, "learning_rate": 0.04, "l2_leaf_reg": 12},
    {"depth": 7, "iterations": 1200, "learning_rate": 0.03, "l2_leaf_reg": 12},
]

results = []

for i, settings in enumerate(experiments, start=1):
    print(f"\nExperiment {i}/{len(experiments)}: {settings}")

    model = CatBoostRegressor(
        **settings,
        loss_function="RMSE",
        verbose=False,
        task_type="CPU",
        thread_count=-1,
        random_seed=42
    )

    start = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start

    predictions = model.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))

    results.append({
        **settings,
        "MAE": mae,
        "RMSE": rmse,
        "training_time_seconds": training_time
    })

    print(f"MAE: {mae:.2f} | RMSE: {rmse:.2f}")
    print(f"Training time: {training_time:.2f} seconds")

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("MAE")

print("\n========== TUNING RESULTS ==========")
print(results_df.to_string(index=False))

results_df.to_csv("outputs/tuning_results.csv", index=False)

print("\nResults saved to outputs/tuning_results.csv")
