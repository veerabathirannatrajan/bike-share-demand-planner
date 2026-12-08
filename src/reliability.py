"""Forecast-time reliability signals and validation-calibrated planning bands."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

import numpy as np
import pandas as pd


MIN_COMPARABLE_TRAINING_DAYS = 8
RARE_WEATHER_FREQUENCY = 0.05
ABNORMAL_DEMAND_RATIO = 0.60
ORDINARY_BAND_QUANTILE = 0.80
UNUSUAL_BAND_QUANTILE = 0.90
PEAK_HOURS_PER_DAY = 3


def is_holiday_season(target_date: str | date | pd.Timestamp) -> bool:
    target = pd.Timestamp(target_date)
    return (target.month == 12 and target.day >= 24) or (
        target.month == 1 and target.day <= 1
    )


def _complete_daily_demand(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"datetime", "cnt", "holiday"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Demand history is missing columns: {sorted(missing)}")
    daily = frame.loc[:, ["datetime", "cnt", "holiday"]].copy()
    daily["datetime"] = pd.to_datetime(daily["datetime"])
    daily["date"] = daily["datetime"].dt.normalize()
    daily["weekday"] = daily["datetime"].dt.day_of_week
    return (
        daily.groupby("date")
        .agg(
            total=("cnt", "sum"),
            hours=("cnt", "count"),
            weekday=("weekday", "first"),
            holiday=("holiday", "first"),
        )
        .loc[lambda values: (values["hours"] == 24) & (values["holiday"] == 0)]
        .copy()
    )


def abnormal_demand_ratios(
    raw: pd.DataFrame,
    training_data: pd.DataFrame,
    before_date: str | date | pd.Timestamp,
) -> dict[pd.Timestamp, float]:
    """Measure observed prior-day totals against training weekday medians."""

    cutoff = pd.Timestamp(before_date).normalize()
    known_training = training_data.loc[
        pd.to_datetime(training_data["datetime"]) < cutoff
    ]
    training_daily = _complete_daily_demand(known_training)
    weekday_medians = training_daily.groupby("weekday")["total"].median()
    past = raw.loc[pd.to_datetime(raw["datetime"]) < cutoff]
    observed = past.loc[:, ["datetime", "cnt", "holiday"]].copy()
    observed["datetime"] = pd.to_datetime(observed["datetime"])
    observed["date"] = observed["datetime"].dt.normalize()
    observed["weekday"] = observed["datetime"].dt.day_of_week
    prior_daily = (
        observed.groupby("date")
        .agg(
            total=("cnt", "sum"),
            weekday=("weekday", "first"),
            holiday=("holiday", "first"),
        )
        .loc[lambda values: values["holiday"] == 0]
    )
    ratios = prior_daily["total"] / prior_daily["weekday"].map(weekday_medians)
    return {
        pd.Timestamp(day): float(ratio)
        for day, ratio in ratios.items()
        if pd.notna(ratio) and np.isfinite(ratio)
    }


def abnormal_demand_dates(
    raw: pd.DataFrame,
    training_data: pd.DataFrame,
    before_date: str | date | pd.Timestamp,
) -> set[pd.Timestamp]:
    """Return prior days more than 40% below their training weekday median."""

    return {
        day
        for day, ratio in abnormal_demand_ratios(raw, training_data, before_date).items()
        if ratio < ABNORMAL_DEMAND_RATIO
    }


def forecast_time_signals(
    raw: pd.DataFrame,
    target_date: str | date | pd.Timestamp,
    training_data: pd.DataFrame | None = None,
) -> dict[str, float | int | bool | None]:
    """Derive reliability signals without reading target-day demand or weather."""

    required = {"datetime", "cnt", "holiday", "weathersit"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Reliability input is missing columns: {sorted(missing)}")

    target = pd.Timestamp(target_date).normalize()
    training = (
        raw.loc[pd.to_datetime(raw["datetime"]) < target].copy()
        if training_data is None
        else training_data
    )
    frame = raw.loc[:, ["datetime", "cnt", "holiday", "weathersit"]].copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["date"] = frame["datetime"].dt.normalize()
    frame["weekday"] = frame["datetime"].dt.day_of_week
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
            weekday=("weekday", "first"),
        )
        .loc[lambda values: (values["hours"] == 24)]
        .copy()
    )
    weather_modes = (
        past.dropna(subset=["weathersit"])
        .groupby(["date", "weathersit"])
        .size()
        .unstack(fill_value=0)
        .idxmax(axis=1)
    )
    daily["weather"] = weather_modes.reindex(daily.index)
    daily["holiday"] = daily.index.map(calendar).fillna(0).astype(int)
    daily["adjacent_holiday"] = [
        (day - pd.Timedelta(days=1) in holiday_dates)
        or (day + pd.Timedelta(days=1) in holiday_dates)
        for day in daily.index
    ]
    target_weekday = target.day_of_week
    target_pattern = (int(target_holiday), int(adjacent_holiday))
    known_training = training.loc[
        pd.to_datetime(training["datetime"]) < target
    ].copy()
    training_daily = _complete_daily_demand(known_training)
    demand_ratios = abnormal_demand_ratios(raw, training, target)
    training_daily["adjacent_holiday"] = [
        (day - pd.Timedelta(days=1) in holiday_dates)
        or (day + pd.Timedelta(days=1) in holiday_dates)
        for day in training_daily.index
    ]
    training_daily["abnormal"] = [
        demand_ratios.get(pd.Timestamp(day), 1.0) < ABNORMAL_DEMAND_RATIO
        for day in training_daily.index
    ]
    comparable = training_daily.loc[
        (training_daily["weekday"] == target_weekday)
        & (training_daily["holiday"] == target_pattern[0])
        & (training_daily["adjacent_holiday"].astype(int) == target_pattern[1])
        & ~training_daily["abnormal"]
    ]
    training_sample_days = int(len(comparable))

    prior_week_date = target - pd.Timedelta(days=7)
    prior_week_ratio = demand_ratios.get(prior_week_date)
    prior_week_abnormal = bool(
        prior_week_ratio is not None and prior_week_ratio < ABNORMAL_DEMAND_RATIO
    )
    if "workingday" in raw:
        workday_frame = raw.loc[:, ["datetime", "workingday"]].copy()
        workday_frame["date"] = pd.to_datetime(
            workday_frame["datetime"]
        ).dt.normalize()
        workingday_by_date = workday_frame.groupby("date")["workingday"].first()
    else:
        workingday_by_date = pd.Series(dtype=int)
    prior_week_workday = bool(
        workingday_by_date.get(prior_week_date, int(prior_week_date.day_of_week < 5))
    )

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
        "holiday_season": is_holiday_season(target),
        "prior_week_workday": prior_week_workday,
        "rare_recent_weather": rare_recent_weather,
        "recent_weather_code": last_weather,
        "recent_weather_frequency": weather_frequency,
        "abnormal_recent_demand": abnormal_recent_demand,
        "abnormal_prior_week_demand": prior_week_abnormal,
        "prior_week_demand_ratio": prior_week_ratio,
        "prior_day_total": prior_day_total,
        "training_sample_days": training_sample_days,
    }


def reliability_badge(
    signals: dict[str, float | int | bool | None],
) -> tuple[str, list[str]]:
    holiday_season = bool(signals.get("holiday_season", False))
    calendar_signal = bool(
        signals["is_holiday"] or signals["adjacent_holiday"] or holiday_season
    )
    rare_weather = bool(signals["rare_recent_weather"])
    abnormal_demand = bool(signals["abnormal_recent_demand"])
    abnormal_prior_week = bool(signals.get("abnormal_prior_week_demand", False))
    sample_count = int(signals["training_sample_days"] or 0)
    flags = [calendar_signal, rare_weather, abnormal_demand, abnormal_prior_week]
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
        if holiday_season:
            reasons.append("The date falls in the known Dec 24-Jan 1 holiday season.")
        elif signals["is_holiday"]:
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
    if abnormal_prior_week:
        ratio = float(signals["prior_week_demand_ratio"] or 0)
        percent_below = round((1 - ratio) * 100)
        reasons.append(
            f"The same weekday last week had about {percent_below}% less demand "
            "than usual for that weekday."
        )
    if sample_count < MIN_COMPARABLE_TRAINING_DAYS:
        reasons.append(
            f"Only {sample_count} prior training days match this weekday and calendar pattern."
        )
    if not reasons:
        reasons.append("No advance holiday, rare-weather, or abnormal-demand signal was detected.")
    return level, reasons


def holiday_backtest_summary(
    backtest: pd.DataFrame,
) -> dict[str, float | int]:
    required = {
        "daily_absolute_error_percent",
        "daily_signed_error_percent",
        "peak_signed_error_percent",
    }
    missing = required - set(backtest.columns)
    if missing:
        raise ValueError(f"Holiday backtest is missing columns: {sorted(missing)}")
    valid = backtest.dropna(subset=sorted(required))
    if valid.empty:
        raise ValueError("Holiday backtest contains no complete observed days.")
    return {
        "days": int(len(valid)),
        "mean_absolute_daily_error_percent": float(
            valid["daily_absolute_error_percent"].mean()
        ),
        "mean_signed_daily_error_percent": float(
            valid["daily_signed_error_percent"].mean()
        ),
        "mean_signed_peak_error_percent": float(
            valid["peak_signed_error_percent"].mean()
        ),
        "median_signed_peak_error_percent": float(
            valid["peak_signed_error_percent"].median()
        ),
    }


def validation_error_evidence(
    validation_forecast: pd.DataFrame,
    raw: pd.DataFrame,
    training_data: pd.DataFrame | None = None,
    *,
    signals_by_date: Mapping[pd.Timestamp, dict[str, float | int | bool | None]] | None = None,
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
        signals = (
            signals_by_date[pd.Timestamp(day)]
            if signals_by_date is not None
            else forecast_time_signals(raw, day, training_data)
        )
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
    training_data: pd.DataFrame | None = None,
    *,
    signals_by_date: Mapping[pd.Timestamp, dict[str, float | int | bool | None]] | None = None,
    report_forecast: pd.DataFrame | None = None,
    report_signals_by_date: Mapping[
        pd.Timestamp, dict[str, float | int | bool | None]
    ] | None = None,
) -> dict[str, object]:
    """Calibrate validation-only hourly bands and report their observed coverage."""

    frame = validation_forecast.copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["date"] = frame["datetime"].dt.normalize()
    valid = frame.dropna(subset=["cnt", "prediction"]).copy()
    if valid.empty:
        raise ValueError("Validation forecasts contain no observed rows for band calibration.")

    levels: dict[pd.Timestamp, str] = {}
    for day in valid["date"].drop_duplicates():
        levels[day] = reliability_badge(
            signals_by_date[pd.Timestamp(day)]
            if signals_by_date is not None
            else forecast_time_signals(raw, day, training_data)
        )[0]
    widths, calibration_counts = _calibrate_band_multipliers(
        frame,
        valid,
        levels,
    )
    validation_coverage = _band_coverage(valid, widths, levels, frame)
    report_coverage: dict[str, float | int] | None = None
    if report_forecast is not None:
        report_frame = report_forecast.copy()
        report_frame["datetime"] = pd.to_datetime(report_frame["datetime"])
        report_frame["date"] = report_frame["datetime"].dt.normalize()
        report_valid = report_frame.dropna(subset=["cnt", "prediction"]).copy()
        report_levels: dict[pd.Timestamp, str] = {}
        for day in report_valid["date"].drop_duplicates():
            signals = (
                report_signals_by_date[pd.Timestamp(day)]
                if report_signals_by_date is not None
                else forecast_time_signals(raw, day, training_data)
            )
            report_levels[pd.Timestamp(day)] = reliability_badge(signals)[0]
        report_coverage = _band_coverage(
            report_valid,
            widths,
            report_levels,
            report_frame,
        )

    ordinary_widths = [
        widths["ordinary_peak"],
        widths["ordinary_off_peak"],
    ]
    unusual_widths = [
        widths["unusual_peak"],
        widths["unusual_off_peak"],
    ]
    return {
        "width_multipliers": widths,
        "calibration_counts": calibration_counts,
        "normal_width": float(max(ordinary_widths)),
        "unusual_width": float(max(unusual_widths)),
        **{
            f"validation_{key}": value
            for key, value in validation_coverage.items()
        },
        "coverage_percent": validation_coverage["overall_coverage_percent"],
        "normal_coverage_percent": validation_coverage[
            "ordinary_coverage_percent"
        ],
        "unusual_coverage_percent": validation_coverage[
            "unusual_coverage_percent"
        ],
        "observed_rows": validation_coverage["observed_rows"],
        "normal_rows": validation_coverage["ordinary_rows"],
        "unusual_rows": validation_coverage["unusual_rows"],
        "report_coverage": report_coverage,
    }


def _calibrate_band_multipliers(
    all_forecasts: pd.DataFrame,
    observed_forecasts: pd.DataFrame,
    levels: Mapping[pd.Timestamp, str],
) -> tuple[dict[str, float], dict[str, int]]:
    forecast = all_forecasts.loc[:, ["datetime", "prediction"]].copy()
    forecast["datetime"] = pd.to_datetime(forecast["datetime"])
    forecast["date"] = forecast["datetime"].dt.normalize()
    forecast["peak"] = False
    for _, day in forecast.groupby("date", sort=False):
        peak_indices = day.nlargest(PEAK_HOURS_PER_DAY, "prediction").index
        forecast.loc[peak_indices, "peak"] = True

    observed = observed_forecasts.copy()
    observed["level"] = observed["date"].map(levels)
    observed = observed.merge(
        forecast[["datetime", "peak"]],
        on="datetime",
        how="left",
        validate="one_to_one",
    )
    observed["relative_error"] = (
        (observed["prediction"] - observed["cnt"]).abs()
        / observed["prediction"].abs().clip(lower=1.0)
    )
    observed["band_group"] = np.where(
        observed["level"] == "High",
        "ordinary",
        "unusual",
    ) + np.where(observed["peak"], "_peak", "_off_peak")

    all_errors = observed["relative_error"]
    widths: dict[str, float] = {}
    counts: dict[str, int] = {}
    for group in (
        "ordinary_peak",
        "ordinary_off_peak",
        "unusual_peak",
        "unusual_off_peak",
    ):
        errors = observed.loc[observed["band_group"] == group, "relative_error"]
        counts[group] = int(len(errors))
        if errors.empty:
            risk_class = group.split("_", maxsplit=1)[0]
            errors = observed.loc[
                observed["band_group"].str.startswith(risk_class),
                "relative_error",
            ]
        if errors.empty:
            errors = all_errors
        quantile = (
            ORDINARY_BAND_QUANTILE
            if group.startswith("ordinary")
            else UNUSUAL_BAND_QUANTILE
        )
        widths[group] = float(errors.quantile(quantile))
    return widths, counts


def _band_coverage(
    observed_forecasts: pd.DataFrame,
    width_multipliers: Mapping[str, float],
    levels: Mapping[pd.Timestamp, str],
    all_forecasts: pd.DataFrame,
) -> dict[str, float | int]:
    if observed_forecasts.empty:
        raise ValueError("Band coverage requires observed forecast rows.")
    observed = observed_forecasts.copy()
    observed["datetime"] = pd.to_datetime(observed["datetime"])
    observed["date"] = observed["datetime"].dt.normalize()
    observed["level"] = observed["date"].map(levels)
    forecast = all_forecasts.loc[:, ["datetime", "prediction"]].copy()
    forecast["datetime"] = pd.to_datetime(forecast["datetime"])
    forecast["date"] = forecast["datetime"].dt.normalize()
    forecast["peak"] = False
    for _, day in forecast.groupby("date", sort=False):
        peak_indices = day.nlargest(PEAK_HOURS_PER_DAY, "prediction").index
        forecast.loc[peak_indices, "peak"] = True
    observed = observed.merge(
        forecast[["datetime", "peak"]],
        on="datetime",
        how="left",
        validate="one_to_one",
    )
    observed["band_group"] = np.where(
        observed["level"] == "High",
        "ordinary",
        "unusual",
    ) + np.where(observed["peak"], "_peak", "_off_peak")
    observed["half_width"] = [
        max(0.0, float(row.prediction))
        * float(width_multipliers[str(row.band_group)])
        for row in observed.itertuples()
    ]
    observed["covered"] = (
        (observed["prediction"] - observed["cnt"]).abs()
        <= observed["half_width"]
    )
    peak = observed.loc[observed["peak"], "covered"]
    ordinary = observed.loc[observed["level"] == "High", "covered"]
    unusual = observed.loc[observed["level"] != "High", "covered"]
    return {
        "overall_coverage_percent": float(observed["covered"].mean() * 100),
        "peak_coverage_percent": float(peak.mean() * 100) if not peak.empty else 0.0,
        "ordinary_coverage_percent": (
            float(ordinary.mean() * 100) if not ordinary.empty else 0.0
        ),
        "unusual_coverage_percent": (
            float(unusual.mean() * 100) if not unusual.empty else 0.0
        ),
        "observed_rows": int(len(observed)),
        "peak_rows": int(len(peak)),
        "ordinary_rows": int(len(ordinary)),
        "unusual_rows": int(len(unusual)),
    }


def planning_band_half_widths(
    day: pd.DataFrame,
    band_report: Mapping[str, object],
    reliability_level: str,
) -> pd.Series:
    """Scale each calibrated band by its forecast and peak/risk category."""

    required = {"datetime", "prediction"}
    missing = required - set(day.columns)
    if missing:
        raise ValueError(f"Forecast day is missing columns: {sorted(missing)}")
    width_multipliers = band_report.get("width_multipliers")
    if not isinstance(width_multipliers, Mapping):
        raise ValueError("Band report is missing calibrated width multipliers.")
    if reliability_level not in {"High", "Medium", "Low"}:
        raise ValueError(f"Unknown reliability level: {reliability_level}")
    peaks = set(day.nlargest(PEAK_HOURS_PER_DAY, "prediction").index)
    risk_class = "ordinary" if reliability_level == "High" else "unusual"
    return pd.Series(
        [
            max(0.0, float(row["prediction"]))
            * float(
                width_multipliers[
                    f"{risk_class}_{'peak' if index in peaks else 'off_peak'}"
                ]
            )
            for index, row in day.iterrows()
        ],
        index=day.index,
        dtype=float,
    )
