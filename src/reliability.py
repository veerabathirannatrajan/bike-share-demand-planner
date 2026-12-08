"""Forecast-time reliability signals and validation-calibrated planning bands."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd


MIN_COMPARABLE_TRAINING_DAYS = 8
RARE_WEATHER_FREQUENCY = 0.05


def forecast_time_signals(
    raw: pd.DataFrame,
    target_date: str | date | pd.Timestamp,
) -> dict[str, float | int | bool | None]:
    """Derive reliability signals without reading target-day demand or weather."""

    required = {"datetime", "cnt", "holiday", "weathersit"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Reliability input is missing columns: {sorted(missing)}")

    target = pd.Timestamp(target_date).normalize()
    frame = raw.loc[:, ["datetime", "cnt", "holiday", "weathersit"]].copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["date"] = frame["datetime"].dt.normalize()
    calendar = frame.groupby("date")["holiday"].first()
    holiday_dates = set(calendar.index[calendar == 1])

    target_holiday = bool(calendar.get(target, 0) == 1)
    previous_holiday = target - pd.Timedelta(days=1) in holiday_dates
    next_holiday = target + pd.Timedelta(days=1) in holiday_dates
    adjacent_holiday = previous_holiday or next_holiday

    past = frame.loc[frame["datetime"] < target].copy()
    daily = (
        past.groupby("date")
        .agg(
            total=("cnt", "sum"),
            hours=("cnt", "count"),
            weekday=("datetime", lambda values: values.iloc[0].day_of_week),
            weather=("weathersit", lambda values: values.mode().iloc[0] if not values.mode().empty else np.nan),
        )
        .loc[lambda values: (values["hours"] == 24)]
        .copy()
    )
    daily["holiday"] = daily.index.map(calendar).fillna(0).astype(int)
    daily["adjacent_holiday"] = [
        (day - pd.Timedelta(days=1) in holiday_dates)
        or (day + pd.Timedelta(days=1) in holiday_dates)
        for day in daily.index
    ]
    target_weekday = target.day_of_week
    target_pattern = (int(target_holiday), int(adjacent_holiday))
    comparable = daily.loc[
        (daily["weekday"] == target_weekday)
        & (daily["holiday"] == target_pattern[0])
        & (daily["adjacent_holiday"].astype(int) == target_pattern[1])
    ]
    training_sample_days = int(len(comparable))

    last_weather: int | None = None
    weather_frequency: float | None = None
    rare_recent_weather = False
    if not daily.empty and daily["weather"].notna().any():
        last_weather = int(daily["weather"].dropna().iloc[-1])
        weather_start = target - pd.Timedelta(days=365)
        weather_history = past.loc[
            (past["datetime"] >= weather_start)
            & (past["weathersit"] == last_weather),
            "weathersit",
        ]
        weather_observations = past.loc[
            (past["datetime"] >= weather_start) & past["weathersit"].notna(),
            "weathersit",
        ]
        if not weather_observations.empty:
            weather_frequency = float(len(weather_history) / len(weather_observations))
            rare_recent_weather = weather_frequency < RARE_WEATHER_FREQUENCY

    abnormal_recent_demand = False
    prior_day_total: float | None = None
    if len(daily) >= 8:
        prior_day_total = float(daily["total"].iloc[-1])
        reference_totals = daily["total"].iloc[-29:-1]
        if len(reference_totals) >= 7:
            median = float(reference_totals.median())
            mad = float((reference_totals - median).abs().median())
            spread = 1.4826 * mad
            if spread == 0:
                spread = float(reference_totals.std(ddof=0))
            abnormal_recent_demand = bool(
                spread > 0 and abs(prior_day_total - median) > 2.0 * spread
            )

    return {
        "is_holiday": target_holiday,
        "adjacent_holiday": adjacent_holiday,
        "rare_recent_weather": rare_recent_weather,
        "recent_weather_code": last_weather,
        "recent_weather_frequency": weather_frequency,
        "abnormal_recent_demand": abnormal_recent_demand,
        "prior_day_total": prior_day_total,
        "training_sample_days": training_sample_days,
    }


def reliability_badge(
    signals: dict[str, float | int | bool | None],
) -> tuple[str, list[str]]:
    calendar_signal = bool(signals["is_holiday"] or signals["adjacent_holiday"])
    rare_weather = bool(signals["rare_recent_weather"])
    abnormal_demand = bool(signals["abnormal_recent_demand"])
    sample_count = int(signals["training_sample_days"] or 0)
    flags = [calendar_signal, rare_weather, abnormal_demand]
    if sample_count < MIN_COMPARABLE_TRAINING_DAYS:
        flags.append(True)
    count = sum(flags)

    if count >= 2 or sample_count < MIN_COMPARABLE_TRAINING_DAYS // 2:
        level = "Low"
    elif count == 1:
        level = "Medium"
    else:
        level = "High"

    reasons: list[str] = []
    if calendar_signal:
        if signals["is_holiday"]:
            reasons.append("The forecast date is a known holiday.")
        else:
            reasons.append("The forecast date is adjacent to a known holiday.")
    if rare_weather:
        frequency = float(signals["recent_weather_frequency"] or 0)
        reasons.append(
            f"The latest observed weather condition appeared in only {frequency:.1%} "
            "of the prior year's observations; tomorrow's weather is unknown."
        )
    if abnormal_demand:
        reasons.append("The latest complete day's demand was unusual versus recent history.")
    if sample_count < MIN_COMPARABLE_TRAINING_DAYS:
        reasons.append(
            f"Only {sample_count} prior training days match this weekday and calendar pattern."
        )
    if not reasons:
        reasons.append("No advance holiday, rare-weather, or abnormal-demand signal was detected.")
    return level, reasons


def validation_error_evidence(
    validation_forecast: pd.DataFrame,
    raw: pd.DataFrame,
) -> dict[str, float | int | None]:
    """Compare daily validation MAE for flagged and high-reliability days."""

    frame = validation_forecast.copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["date"] = frame["datetime"].dt.normalize()
    rows: list[dict[str, float | int | bool | str]] = []
    for day, group in frame.groupby("date"):
        observed = group.dropna(subset=["cnt", "prediction"])
        if observed.empty:
            continue
        signals = forecast_time_signals(raw, day)
        level, _ = reliability_badge(signals)
        rows.append(
            {
                "date": day,
                "daily_mae": float((observed["prediction"] - observed["cnt"]).abs().mean()),
                "unusual": level != "High",
            }
        )
    daily = pd.DataFrame(rows)
    if daily.empty:
        raise ValueError("Validation forecasts contain no observed daily targets.")
    unusual = daily.loc[daily["unusual"], "daily_mae"]
    normal = daily.loc[~daily["unusual"], "daily_mae"]
    unusual_mean = float(unusual.mean()) if not unusual.empty else None
    normal_mean = float(normal.mean()) if not normal.empty else None
    higher_percent = None
    if unusual_mean is not None and normal_mean is not None and normal_mean > 0:
        higher_percent = (unusual_mean - normal_mean) / normal_mean * 100
    return {
        "unusual_days": int(len(unusual)),
        "normal_days": int(len(normal)),
        "unusual_daily_mae": unusual_mean,
        "normal_daily_mae": normal_mean,
        "higher_percent": higher_percent,
    }


def validation_band_report(
    validation_forecast: pd.DataFrame,
    raw: pd.DataFrame,
) -> dict[str, float | int]:
    """Calibrate wider empirical bands for unusual days and measure coverage."""

    frame = validation_forecast.copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["date"] = frame["datetime"].dt.normalize()
    frame["absolute_error"] = (frame["prediction"] - frame["cnt"]).abs()
    valid = frame.dropna(subset=["cnt", "prediction"]).copy()
    if valid.empty:
        raise ValueError("Validation forecasts contain no observed rows for band calibration.")

    levels: dict[pd.Timestamp, str] = {}
    for day in valid["date"].drop_duplicates():
        levels[day] = reliability_badge(forecast_time_signals(raw, day))[0]
    valid["level"] = valid["date"].map(levels)
    ordinary_errors = valid.loc[valid["level"] == "High", "absolute_error"]
    unusual_errors = valid.loc[valid["level"] != "High", "absolute_error"]
    all_errors = valid["absolute_error"]
    normal_width = float(
        ordinary_errors.quantile(0.80) if not ordinary_errors.empty else all_errors.quantile(0.80)
    )
    unusual_width = float(
        max(
            unusual_errors.quantile(0.90) if not unusual_errors.empty else all_errors.quantile(0.90),
            all_errors.quantile(0.90),
            normal_width,
        )
    )
    valid["band_width"] = np.where(valid["level"] == "High", normal_width, unusual_width)
    valid["covered"] = valid["absolute_error"] <= valid["band_width"]
    normal = valid.loc[valid["level"] == "High", "covered"]
    unusual = valid.loc[valid["level"] != "High", "covered"]
    return {
        "normal_width": normal_width,
        "unusual_width": unusual_width,
        "coverage_percent": float(valid["covered"].mean() * 100),
        "normal_coverage_percent": float(normal.mean() * 100) if not normal.empty else 0.0,
        "unusual_coverage_percent": float(unusual.mean() * 100) if not unusual.empty else 0.0,
        "observed_rows": int(len(valid)),
        "normal_rows": int(len(normal)),
        "unusual_rows": int(len(unusual)),
    }
