
import pandas as pd
import numpy as np
import shap

from catboost import CatBoostRegressor

from forecasting import FEATURES

# =====================================
# 1. LOAD DATA AND TRAINED MODEL
# =====================================

validation = pd.read_csv(
    "data/processed/validation_features.csv"
)

X_val = validation[FEATURES]
y_val = validation["cnt"]

model = CatBoostRegressor()

model.load_model("models/catboost_model.cbm")

print("CatBoost model loaded successfully!")


# =====================================
# 2. CALCULATE SHAP VALUES
# =====================================

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_val)

base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

print("SHAP calculation completed!")
print("SHAP matrix shape:", np.asarray(shap_values).shape)
print(f"Base value: {base_value:.2f}")


# =====================================
# 3. GLOBAL FEATURE IMPORTANCE
# =====================================

importance = pd.DataFrame({
    "feature": FEATURES,
    "mean_absolute_shap": np.abs(shap_values).mean(axis=0)
})

importance = importance.sort_values(
    "mean_absolute_shap",
    ascending=False
)

print("\nGLOBAL FEATURE IMPORTANCE")
print("=========================")
print(importance.to_string(index=False))


# =====================================
# 4. SAVE SHAP VALUES
# =====================================

shap_df = pd.DataFrame(
    shap_values,
    columns=[f"shap_{feature}" for feature in FEATURES]
)

shap_df.insert(
    0,
    "datetime",
    validation["datetime"]
)

shap_df["actual"] = y_val
shap_df["prediction"] = model.predict(X_val)
shap_df["base_value"] = base_value

shap_df.to_csv(
    "outputs/catboost_shap_values.csv",
    index=False
)

importance.to_csv(
    "outputs/shap_feature_importance.csv",
    index=False
)

print("\nSaved:")
print("- outputs/catboost_shap_values.csv")
print("- outputs/shap_feature_importance.csv")


# =====================================
# 5. CHECK EXPLANATION FIDELITY
# =====================================

reconstructed = (
    base_value + np.asarray(shap_values).sum(axis=1)
)

predictions = model.predict(X_val)

max_difference = np.max(
    np.abs(reconstructed - predictions)
)

print("\nSHAP FIDELITY CHECK")
print("===================")
print(f"Maximum reconstruction error: {max_difference:.8f}")

if max_difference < 0.01:
    print("PASS: SHAP contributions reconstruct predictions.")
else:
    print("WARNING: Check SHAP additivity.")
