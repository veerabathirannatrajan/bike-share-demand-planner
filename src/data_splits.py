
import pandas as pd
from pathlib import Path

# Load cleaned hourly data
DATA_PATH = Path("data/raw/hour.csv")

df = pd.read_csv(DATA_PATH)

# Create datetime
df["datetime"] = (
    pd.to_datetime(df["dteday"])
    + pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("datetime").reset_index(drop=True)

# Find the final calendar date
last_date = df["datetime"].max().normalize()

# Define chronological boundaries
test_start = last_date - pd.Timedelta(days=27)
validation_start = test_start - pd.Timedelta(days=28)

# Split using calendar dates
train = df[df["datetime"] < validation_start]

validation = df[
    (df["datetime"] >= validation_start) &
    (df["datetime"] < test_start)
]

test = df[df["datetime"] >= test_start]

# Display results
print("TRAINING PERIOD")
print(train["datetime"].min(), "to", train["datetime"].max())
print("Records:", len(train))

print("\nVALIDATION PERIOD")
print(validation["datetime"].min(), "to", validation["datetime"].max())
print("Records:", len(validation))

print("\nTEST PERIOD")
print(test["datetime"].min(), "to", test["datetime"].max())
print("Records:", len(test))

# Save splits
Path("data/processed").mkdir(parents=True, exist_ok=True)

train.to_csv("data/processed/train.csv", index=False)
validation.to_csv("data/processed/validation.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

print("\nAll three splits saved successfully!")
