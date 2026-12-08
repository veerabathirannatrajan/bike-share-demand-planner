
import pandas as pd
import numpy as np

from catboost import CatBoostRegressor

from forecasting import FEATURES


# =====================================
# 1. LOAD MODEL AND VALIDATION DATA
# =====================================

validation = pd.read_csv(
    "data/processed/validation_features.csv"
)

model = CatBoostRegressor()
model.load_model("models/catboost_model.cbm")

X = validation[FEATURES].copy()

# Select rows where yesterday's same-hour demand exists.
valid_rows = X.dropna(subset=["lag_24"]).head(10).copy()

# =====================================
# 2. ORIGINAL PREDICTIONS
# =====================================

original_predictions = model.predict(valid_rows)

# =====================================
# 3. COUNTERFACTUAL INPUT
# =====================================

counterfactual = valid_rows.copy()

# Increase yesterday's same-hour demand by 50 bikes.
counterfactual["lag_24"] = (
    counterfactual["lag_24"] + 50
)

counterfactual_predictions = model.predict(
    counterfactual
)

# =====================================
# 4. COMPARE RESULTS
# =====================================

results = pd.DataFrame({
    "datetime": validation.loc[
        valid_rows.index, "datetime"
    ].values,

    "original_lag_24": valid_rows["lag_24"].values,

    "counterfactual_lag_24": (
        counterfactual["lag_24"].values
    ),

    "original_prediction": original_predictions,

    "counterfactual_prediction": (
        counterfactual_predictions
    )
})

results["prediction_change"] = (
    results["counterfactual_prediction"]
    - results["original_prediction"]
)

print("\nCOUNTERFACTUAL VALIDATION")
print("=========================")

print(results.round(2).to_string(index=False))

print("\nSUMMARY")
print("=======")

print(
    "Average original prediction:",
    round(results["original_prediction"].mean(), 2)
)

print(
    "Average counterfactual prediction:",
    round(results["counterfactual_prediction"].mean(), 2)
)

print(
    "Average prediction change:",
    round(results["prediction_change"].mean(), 2)
)

print(
    "Rows with increased predictions:",
    (results["prediction_change"] > 0).sum()
)

print(
    "Rows with decreased predictions:",
    (results["prediction_change"] < 0).sum()
)

results.to_csv(
    "outputs/counterfactual_results.csv",
    index=False
)

print("\nSaved: outputs/counterfactual_results.csv")
