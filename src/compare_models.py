
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load validation predictions
baseline = pd.read_csv("outputs/baseline_validation.csv")
catboost = pd.read_csv("outputs/catboost_validation.csv")
sarimax = pd.read_csv("outputs/sarimax_validation.csv")

# Merge on common timestamps for a fair comparison
comparison = (
    baseline[["datetime", "cnt", "prediction"]]
    .rename(columns={"prediction": "baseline_prediction"})
    .merge(
        catboost[["datetime", "prediction"]]
        .rename(columns={"prediction": "catboost_prediction"}),
        on="datetime"
    )
    .merge(
        sarimax[["datetime", "prediction"]]
        .rename(columns={"prediction": "sarimax_prediction"}),
        on="datetime"
    )
)

results = []

for name, column in [
    ("Seasonal Profile", "baseline_prediction"),
    ("CatBoost", "catboost_prediction"),
    ("SARIMAX", "sarimax_prediction")
]:
    mae = mean_absolute_error(
        comparison["cnt"],
        comparison[column]
    )

    rmse = np.sqrt(
        mean_squared_error(
            comparison["cnt"],
            comparison[column]
        )
    )

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "Observations": len(comparison)
    })

results_df = pd.DataFrame(results)

print("\nFINAL FAIR MODEL COMPARISON")
print("===========================")
print(results_df.to_string(index=False))

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nSaved: outputs/model_comparison.csv")
