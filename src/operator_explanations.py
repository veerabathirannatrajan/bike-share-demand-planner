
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

shap_df = pd.read_csv(
    "outputs/catboost_shap_values.csv"
)

model = CatBoostRegressor()
model.load_model("models/catboost_model.cbm")

# =====================================
# 2. SELECT A VALIDATION HOUR
# =====================================

row_number = 100

row = validation.iloc[row_number]
shap_row = shap_df.iloc[row_number]

print("\nSELECTED FORECAST")
print("=================")

print("Date and time:", row["datetime"])
print("Actual demand:", row["cnt"])
print("Predicted demand:", round(shap_row["prediction"], 2))


# =====================================
# 3. GET TOP THREE SHAP REASONS
# =====================================

contributions = []

for feature in FEATURES:

    shap_value = shap_row[f"shap_{feature}"]

    contributions.append({
        "feature": feature,
        "reason": FEATURE_NAMES[feature],
        "contribution": shap_value
    })

contributions_df = pd.DataFrame(contributions)

contributions_df["absolute_contribution"] = (
    contributions_df["contribution"].abs()
)

top_three = contributions_df.sort_values(
    "absolute_contribution",
    ascending=False
).head(3)


# =====================================
# 4. PRINT OPERATOR EXPLANATION
# =====================================

print("\nTOP THREE REASONS")
print("=================")

for index, item in enumerate(
    top_three.to_dict("records"),
    start=1
):

    direction = (
        "increased"
        if item["contribution"] > 0
        else "decreased"
    )

    print(
        f"{index}. {item['reason']} "
        f"{direction} predicted demand by "
        f"{abs(item['contribution']):.2f} bikes."
    )


# =====================================
# 5. SHAP RECONSTRUCTION
# =====================================

reconstructed = (
    shap_row["base_value"]
    + sum(
        shap_row[f"shap_{feature}"]
        for feature in FEATURES
    )
)

print("\nEXPLANATION CHECK")
print("=================")

print(f"Base value: {shap_row['base_value']:.2f}")
print(f"Reconstructed prediction: {reconstructed:.2f}")
print(f"Model prediction: {shap_row['prediction']:.2f}")

print(
    "Reconstruction difference:",
    round(abs(reconstructed - shap_row["prediction"]), 8)
)
