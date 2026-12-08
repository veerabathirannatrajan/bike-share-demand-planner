"""Backward-compatible imports for the leakage-safe forecasting module."""

from forecasting import FEATURES, FEATURE_NAMES, create_daily_features

__all__ = ["FEATURES", "FEATURE_NAMES", "create_daily_features"]


if __name__ == "__main__":
    print("Feature engineering is implemented in src/forecasting.py.")
