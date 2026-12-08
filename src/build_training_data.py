
import pandas as pd
from pathlib import Path

from feature_engineering import create_daily_features

# Load original dataset
df = pd.read_csv("data/raw/hour.csv")

df["datetime"] = (
    pd.to_datetime(df["dteday"])
    + pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("datetime").reset_index(drop=True)

# Calendar information known in advance
calendar = (
    df.groupby("dteday")
    .first()[["season", "holiday", "workingday"]]
)

calendar.index = pd.to_datetime(calendar.index)

def build_examples(start_date, end_date):

    examples = []

    dates = pd.date_range(start_date, end_date, freq="D")

    for target_date in dates:

        # Only observations before the forecast day
        history = df[
            df["datetime"] < target_date
        ].copy()

        if len(history) < 168:
            continue

        # Generate 24 forecast feature rows
        features = create_daily_features(
            history,
            target_date
        )

        # Add known calendar information
        if target_date not in calendar.index:
            continue

        cal = calendar.loc[target_date]

        features["season"] = cal["season"]
        features["holiday"] = cal["holiday"]
        features["workingday"] = cal["workingday"]

        # Actual targets are labels, never input features
        actual = df[
            df["datetime"].dt.normalize() == target_date
        ][["datetime", "cnt"]]

        # Match actual rentals to forecast hours
        merged = features.merge(
            actual,
            on="datetime",
            how="inner"
        )

        examples.append(merged)

    if not examples:
        return pd.DataFrame()

    return pd.concat(examples, ignore_index=True)


# Training examples
train_data = build_examples(
    "2011-01-08",
    "2012-11-05"
)

# Validation examples
validation_data = build_examples(
    "2012-11-06",
    "2012-12-03"
)

# Save
Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

train_data.to_csv(
    "data/processed/train_features.csv",
    index=False
)

validation_data.to_csv(
    "data/processed/validation_features.csv",
    index=False
)

print("TRAINING EXAMPLES:", train_data.shape)
print("VALIDATION EXAMPLES:", validation_data.shape)

print("\nTraining columns:")
print(train_data.columns.tolist())

print("\nMissing values:")
print(train_data.isnull().sum())

print("\nTraining data created successfully!")
