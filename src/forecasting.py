"""Leakage-safe feature engineering and rolling forecasts for the planner.

The project forecasts one calendar day at a time.  Every feature row is
constructed from the history strictly before that day; missing historical
hours are forward-filled only from information already available.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


FEATURES = [
    "hour",
    "weekday",
    "month",
    "day",
    "year",
    "day_of_year",
    "weekend",
    "is_rush_hour",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "lag_24",
    "lag_168",
    "mean_24h",
    "mean_7d",
    "median_7d",
    "trend_24h_vs_7d",
    "season",
    "holiday",
    "workingday",
    "lag_48",
    "lag_72",
    "lag_336",
    "lag_504",
    "same_hour_mean_4w",
    "same_hour_mean_8w",
    "same_hour_median_8w",
    "same_weekday_hour_mean_4w",
    "same_weekday_hour_mean_8w",
    "previous_day_total",
    "previous_week_total",
    "same_weekday_last_week_total",
    "hour_share_previous_day",
    "hour_share_four_week_profile",
    "recent_level_change",
    "week_level_change",
]

FEATURE_NAMES = {
    "hour": "Time of day",
    "weekday": "Day of week",
    "month": "Month of year",
    "day": "Day of month",
    "year": "Year trend",
    "day_of_year": "Seasonal position in year",
    "weekend": "Weekend pattern",
    "is_rush_hour": "Commute-hour pattern",
    "hour_sin": "Cyclical time-of-day pattern",
    "hour_cos": "Cyclical time-of-day pattern",
    "weekday_sin": "Cyclical day-of-week pattern",
    "weekday_cos": "Cyclical day-of-week pattern",
    "lag_24": "Demand at the same hour yesterday",
    "lag_168": "Demand at the same hour last week",
    "mean_24h": "Recent 24-hour average demand",
    "mean_7d": "Recent seven-day average demand",
    "median_7d": "Recent seven-day median demand",
    "trend_24h_vs_7d": "Recent demand versus seven-day level",
    "season": "Seasonal pattern",
    "holiday": "Holiday pattern",
    "workingday": "Working-day pattern",
    "lag_48": "Demand at the same hour two days ago",
    "lag_72": "Demand at the same hour three days ago",
    "lag_336": "Demand at the same hour two weeks ago",
    "lag_504": "Demand at the same hour three weeks ago",
    "same_hour_mean_4w": "Four-week same-hour average",
    "same_hour_mean_8w": "Eight-week same-hour average",
    "same_hour_median_8w": "Eight-week same-hour median",
    "same_weekday_hour_mean_4w": "Four-week same-weekday-hour average",
    "same_weekday_hour_mean_8w": "Eight-week same-weekday-hour average",
    "previous_day_total": "Previous-day demand level",
    "previous_week_total": "Recent seven-day demand level",
    "same_weekday_last_week_total": "Recent week demand level",
    "hour_share_previous_day": "Share of previous-day demand at this hour",
    "hour_share_four_week_profile": "Share of recent same-hour profile",
    "recent_level_change": "Recent hourly demand change",
    "week_level_change": "Week-over-week hourly change",
    "latest_observed_weather": "Most recently observed weather",
    "prior_week_weather_mode": "Most common weather in the prior week",
    "prior_week_weather_frequency": "Prior-week weather frequency",
    "climatology_weather_mode": "Most common weather in prior same-month history",
    "climatology_weather_frequency": "Prior same-month weather frequency",
}

WEATHER_FEATURES = [
    "latest_observed_weather",
    "prior_week_weather_mode",
    "prior_week_weather_frequency",
    "climatology_weather_mode",
    "climatology_weather_frequency",
]


def load_hourly_data(root: Path) -> pd.DataFrame:
    """Load and sort the public hourly dataset without inventing target rows."""

    raw = pd.read_csv(root / "data" / "raw" / "hour.csv")
    raw["datetime"] = (
        pd.to_datetime(raw["dteday"])
        + pd.to_timedelta(raw["hr"], unit="h")
    )
    raw = raw.sort_values("datetime").reset_index(drop=True)
    if raw["datetime"].duplicated().any():
        raise ValueError("The source data contains duplicate timestamps.")
    return raw


def calendar_lookup(raw: pd.DataFrame) -> pd.DataFrame:
    """Return known-in-advance calendar fields indexed by calendar date."""

    calendar = raw.groupby(raw["datetime"].dt.normalize()).first()
    return calendar[["season", "holiday", "workingday"]].copy()


def _history_series(history: pd.DataFrame, target_date: pd.Timestamp) -> pd.Series:
    """Create an hourly history, filling only from past information."""

    target_date = pd.Timestamp(target_date).normalize()
    past = history.loc[history["datetime"] < target_date, ["datetime", "cnt"]]
    if past.empty:
        raise ValueError("No historical data is available before the forecast date.")

    series = past.drop_duplicates("datetime").set_index("datetime")["cnt"].sort_index()
    full_index = pd.date_range(series.index.min(), target_date - pd.Timedelta(hours=1), freq="h")
    series = series.reindex(full_index)

    # A missing past observation is not treated as zero.  Forward-fill is an
    # online-safe carry-forward; the remaining leading gap uses a past-only
    # median, never a value from the forecast day or later.
    fallback = float(series.dropna().median()) if series.notna().any() else 0.0
    return series.ffill().fillna(fallback)


def _calendar_value(calendar: pd.DataFrame, target_date: pd.Timestamp, column: str) -> int:
    date = pd.Timestamp(target_date).normalize()
    if date in calendar.index:
        return int(calendar.loc[date, column])
    if column == "workingday":
        return int(date.day_of_week < 5)
    return 0


def create_daily_features(
    history: pd.DataFrame,
    target_date: str | pd.Timestamp,
    calendar: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build exactly 24 features using only observations before ``target_date``."""

    target_date = pd.Timestamp(target_date).normalize()
    calendar = calendar if calendar is not None else pd.DataFrame()
    hourly = _history_series(history, target_date)
    previous_24h = hourly.iloc[-24:]
    previous_7d = hourly.iloc[-168:]
    mean_24h = float(previous_24h.mean())
    mean_7d = float(previous_7d.mean())
    median_7d = float(previous_7d.median())
    start = hourly.index.min()
    latest_observed_weather = np.nan
    prior_week_weather_mode = np.nan
    prior_week_weather_frequency = np.nan
    climatology_weather: dict[int, tuple[float, float]] = {}
    if "weathersit" in history:
        weather = (
            history.loc[
                (history["datetime"] < target_date)
                & history["weathersit"].notna(),
                ["datetime", "weathersit"],
            ]
            .drop_duplicates("datetime")
            .sort_values("datetime")
            .set_index("datetime")["weathersit"]
        )
        if not weather.empty:
            latest_observed_weather = float(weather.iloc[-1])
            recent_weather = weather.loc[
                weather.index >= target_date - pd.Timedelta(days=7)
            ]
            if not recent_weather.empty:
                modes = recent_weather.mode()
                prior_week_weather_mode = float(modes.iloc[0])
                prior_week_weather_frequency = float(
                    (recent_weather == prior_week_weather_mode).mean()
                )
            for hour in range(24):
                same_month_hour = weather.loc[
                    (weather.index.month == target_date.month)
                    & (weather.index.hour == hour)
                ]
                if not same_month_hour.empty:
                    modes = same_month_hour.mode()
                    mode = float(modes.iloc[0])
                    climatology_weather[hour] = (
                        mode,
                        float((same_month_hour == mode).mean()),
                    )

    rows: list[dict[str, float | int | pd.Timestamp]] = []
    for hour in range(24):
        timestamp = target_date + pd.Timedelta(hours=hour)
        lag_24 = float(hourly.get(timestamp - pd.Timedelta(hours=24), mean_24h))
        lag_168 = float(hourly.get(timestamp - pd.Timedelta(hours=168), mean_7d))
        rows.append(
            {
                "datetime": timestamp,
                "hour": hour,
                "weekday": timestamp.day_of_week,
                "month": timestamp.month,
                "day": timestamp.day,
                "year": timestamp.year,
                "day_of_year": timestamp.day_of_year,
                "weekend": int(timestamp.day_of_week >= 5),
                "is_rush_hour": int(timestamp.day_of_week < 5 and hour in {7, 8, 9, 16, 17, 18, 19}),
                "hour_sin": np.sin(2 * np.pi * hour / 24),
                "hour_cos": np.cos(2 * np.pi * hour / 24),
                "weekday_sin": np.sin(2 * np.pi * timestamp.day_of_week / 7),
                "weekday_cos": np.cos(2 * np.pi * timestamp.day_of_week / 7),
                "lag_24": lag_24,
                "lag_168": lag_168,
                "mean_24h": mean_24h,
                "mean_7d": mean_7d,
                "median_7d": median_7d,
                "trend_24h_vs_7d": mean_24h / max(mean_7d, 1.0),
                "season": _calendar_value(calendar, timestamp, "season"),
                "holiday": _calendar_value(calendar, timestamp, "holiday"),
                "workingday": _calendar_value(calendar, timestamp, "workingday"),
                "lag_48": float(hourly.get(timestamp - pd.Timedelta(days=2), mean_24h)),
                "lag_72": float(hourly.get(timestamp - pd.Timedelta(days=3), mean_24h)),
                "lag_336": float(hourly.get(timestamp - pd.Timedelta(days=14), mean_7d)),
                "lag_504": float(hourly.get(timestamp - pd.Timedelta(days=21), mean_7d)),
                "same_hour_mean_4w": float(np.nanmean([
                    hourly.get(timestamp - pd.Timedelta(days=7 * offset), np.nan)
                    for offset in range(1, 5)
                ])),
                "same_hour_mean_8w": float(np.nanmean([
                    hourly.get(timestamp - pd.Timedelta(days=7 * offset), np.nan)
                    for offset in range(1, 9)
                ])),
                "same_hour_median_8w": float(np.nanmedian([
                    hourly.get(timestamp - pd.Timedelta(days=7 * offset), np.nan)
                    for offset in range(1, 9)
                ])),
                "same_weekday_hour_mean_4w": float(np.nanmean([
                    hourly.get(timestamp - pd.Timedelta(days=7 * offset), np.nan)
                    for offset in range(1, 5)
                ])),
                "same_weekday_hour_mean_8w": float(np.nanmean([
                    hourly.get(timestamp - pd.Timedelta(days=7 * offset), np.nan)
                    for offset in range(1, 9)
                ])),
                "previous_day_total": float(hourly.loc[
                    timestamp.normalize() - pd.Timedelta(days=1):
                    timestamp.normalize() - pd.Timedelta(hours=1)
                ].sum()),
                "previous_week_total": float(hourly.loc[
                    timestamp - pd.Timedelta(days=7):
                    timestamp - pd.Timedelta(hours=1)
                ].sum()),
                "same_weekday_last_week_total": float(hourly.loc[
                    timestamp - pd.Timedelta(days=7):
                    timestamp - pd.Timedelta(days=1)
                ].sum()),
                "hour_share_previous_day": float(lag_24 / max(
                    hourly.loc[
                        timestamp.normalize() - pd.Timedelta(days=1):
                        timestamp.normalize() - pd.Timedelta(hours=1)
                    ].sum(), 1.0
                )),
                "hour_share_four_week_profile": float(
                    np.nanmean([
                        hourly.get(timestamp - pd.Timedelta(days=7 * offset), np.nan)
                        for offset in range(1, 5)
                    ]) / max(
                        np.nansum([
                            hourly.get(timestamp - pd.Timedelta(days=7 * offset), np.nan)
                            for offset in range(1, 5)
                        ]),
                        1.0,
                    )
                ),
                "recent_level_change": lag_24 - float(hourly.get(timestamp - pd.Timedelta(days=48), mean_24h)),
                "week_level_change": lag_168 - float(hourly.get(timestamp - pd.Timedelta(days=336), mean_7d)),
                "latest_observed_weather": latest_observed_weather,
                "prior_week_weather_mode": prior_week_weather_mode,
                "prior_week_weather_frequency": prior_week_weather_frequency,
                "climatology_weather_mode": climatology_weather.get(hour, (np.nan, np.nan))[0],
                "climatology_weather_frequency": climatology_weather.get(hour, (np.nan, np.nan))[1],
                "days_since_start": (timestamp.normalize() - start.normalize()).days,
            }
        )
    return pd.DataFrame(rows)


def build_examples(
    raw: pd.DataFrame,
    calendar: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Build daily-ahead examples, retaining all 24 target timestamps."""

    dates = pd.date_range(pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize(), freq="D")
    examples: list[pd.DataFrame] = []
    for target_date in dates:
        history = raw.loc[raw["datetime"] < target_date]
        if history.empty:
            continue
        features = create_daily_features(history, target_date, calendar)
        actual = raw.loc[
            raw["datetime"].dt.normalize() == target_date,
            ["datetime", "cnt"],
        ]
        day = features.merge(actual, on="datetime", how="left")
        day["actual_available"] = day["cnt"].notna()
        examples.append(day)
    if not examples:
        return pd.DataFrame(columns=["datetime", *FEATURES, "days_since_start", "cnt", "actual_available"])
    return pd.concat(examples, ignore_index=True)


def rolling_forecast(
    model,
    raw: pd.DataFrame,
    calendar: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    prediction_name: str = "prediction",
    feature_columns: list[str] | None = None,
    oracle_weather: bool = False,
    external_input_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Forecast one day at a time and return 24 rows for every calendar day.

    After a day is forecast, observed counts are revealed to the next day.  If
    the source has no row for an hour, that hour's own forecast is carried
    forward as an operational proxy so later lag features remain defined.
    ``oracle_weather`` is a deliberately non-operational benchmark that reads
    the target day's observed weather; never enable it for production forecasts.
    """

    start_date = pd.Timestamp(start_date).normalize()
    end_date = pd.Timestamp(end_date).normalize()
    history_columns = ["datetime", "cnt"]
    if "weathersit" in raw:
        history_columns.append("weathersit")
    history = raw.loc[raw["datetime"] < start_date, history_columns].copy()
    weather_history = (
        raw.set_index("datetime")["weathersit"]
        if "weathersit" in raw
        else None
    )
    model_features = feature_columns or FEATURES
    if oracle_weather and "weathersit" not in raw:
        raise ValueError("Oracle-weather comparison requires observed weather values.")
    external_columns: list[str] = []
    external_by_datetime: pd.DataFrame | None = None
    if external_input_table is not None:
        if "datetime" not in external_input_table:
            raise ValueError("External input table must include datetime.")
        external_columns = [
            column for column in external_input_table.columns if column != "datetime"
        ]
        prohibited = {"cnt", "weathersit", "temp", "hum", "windspeed"}
        if prohibited.intersection(external_columns):
            raise ValueError("External forecast inputs cannot contain observed outcomes.")
        if not set(external_columns).issubset(model_features):
            raise ValueError(
                "Every external input must be included in the model feature list."
            )
        external_by_datetime = external_input_table.copy()
        external_by_datetime["datetime"] = pd.to_datetime(
            external_by_datetime["datetime"]
        )
        if external_by_datetime["datetime"].duplicated().any():
            raise ValueError("External input timestamps must be unique.")
        external_by_datetime = external_by_datetime.set_index("datetime")
    days: list[pd.DataFrame] = []

    for target_date in pd.date_range(start_date, end_date, freq="D"):
        features = create_daily_features(history, target_date, calendar)
        if external_by_datetime is not None:
            external = external_by_datetime.reindex(features["datetime"])
            if external.isna().any().any():
                raise ValueError(
                    f"External input table does not cover {target_date.date()}."
                )
            for column in external_columns:
                features[column] = external[column].to_numpy()
        if oracle_weather:
            features["weathersit"] = weather_history.reindex(
                features["datetime"]
            ).to_numpy()
        predictions = np.asarray(model.predict(features[model_features]), dtype=float)
        predictions = np.clip(predictions, 0, None)
        timestamps = features["datetime"]
        actual = raw.set_index("datetime")["cnt"].reindex(timestamps).to_numpy()
        day = features.copy()
        day[prediction_name] = predictions
        day["cnt"] = actual
        day["actual_available"] = ~pd.isna(actual)
        day["forecast_date"] = target_date
        days.append(day)

        revealed = pd.DataFrame(
            {
                "datetime": timestamps,
                "cnt": np.where(pd.isna(actual), predictions, actual),
            }
        )
        if weather_history is not None:
            revealed["weathersit"] = weather_history.reindex(timestamps).to_numpy()
        history = pd.concat([history, revealed], ignore_index=True)

    return pd.concat(days, ignore_index=True)


def seasonal_naive_forecast(
    raw: pd.DataFrame,
    calendar: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Generate a transparent four-week same-hour seasonal profile forecast."""

    class SeasonalProfile:
        def predict(self, features: pd.DataFrame) -> np.ndarray:
            return features["same_hour_mean_4w"].to_numpy()

    return rolling_forecast(SeasonalProfile(), raw, calendar, start_date, end_date)


def evaluate_forecast(forecast: pd.DataFrame, prediction_column: str = "prediction") -> dict[str, float | int]:
    """Evaluate only rows with an observed target."""

    valid = forecast.dropna(subset=["cnt", prediction_column]).copy()
    if valid.empty:
        raise ValueError("There are no observed target rows to evaluate.")
    errors = valid[prediction_column] - valid["cnt"]
    return {
        "MAE": float(np.abs(errors).mean()),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "Observations": int(len(valid)),
        "Forecast rows": int(len(forecast)),
        "Unavailable actuals": int(forecast["cnt"].isna().sum()),
    }
