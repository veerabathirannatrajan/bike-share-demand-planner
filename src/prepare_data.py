
import pandas as pd
import numpy as np
from pathlib import Path

# Load dataset
DATA_PATH = Path("data/raw/hour.csv")

df = pd.read_csv(DATA_PATH)

# Create timestamp
df["datetime"] = (
    pd.to_datetime(df["dteday"])
    + pd.to_timedelta(df["hr"], unit="h")
)

# Sort chronologically
df = df.sort_values("datetime").reset_index(drop=True)

# Remove unnecessary and leakage columns
df = df.drop(
    columns=["instant", "dteday", "casual", "registered"],
    errors="ignore"
)

print("Dataset loaded:", df.shape)
print(df.head())

# Check duplicate timestamps
print("Duplicate timestamps:", df["datetime"].duplicated().sum())

# Check missing timestamps
full_index = pd.date_range(
    start=df["datetime"].min(),
    end=df["datetime"].max(),
    freq="h"
)

missing = full_index.difference(df["datetime"])

print("Missing hourly timestamps:", len(missing))
print("Data preparation inspection complete!")
