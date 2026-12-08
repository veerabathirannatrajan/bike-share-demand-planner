"""Helpers for validation-only model experiments and synthetic weather inputs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


WEATHER_LEVELS = (1, 2, 3)
WEATHER_FEATURES_BY_LEVEL = {
    level: (
        f"temp_c_{level}x",
        f"humidity_pct_{level}x",
        f"wind_speed_kmh_{level}x",
        f"weather_condition_{level}x",
    )
    for level in WEATHER_LEVELS
}


def add_christmas_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add known-calendar distance to Christmas and Dec 24-Jan 1 flags."""

    if "datetime" not in frame:
        raise ValueError("Calendar features require a datetime column.")

    result = frame.copy()
    dates = pd.to_datetime(result["datetime"]).dt.normalize()
    distances: list[int] = []
    for day in dates:
        candidates = [
            pd.Timestamp(year=day.year + offset, month=12, day=25)
            for offset in (-1, 0, 1)
            if day.year + offset > 0
        ]
        christmas = min(candidates, key=lambda value: abs((value - day).days))
        distances.append(int((christmas - day).days))
    result["days_to_christmas"] = distances
    result["christmas_window"] = (
        ((dates.dt.month == 12) & (dates.dt.day >= 24))
        | ((dates.dt.month == 1) & (dates.dt.day <= 1))
    ).astype(int)
    return result


def weather_features_for_level(level: int) -> tuple[str, ...]:
    try:
        return WEATHER_FEATURES_BY_LEVEL[level]
    except KeyError as error:
        raise ValueError(f"Weather noise level must be one of {WEATHER_LEVELS}.") from error


def create_assumed_weather_table(
    raw: pd.DataFrame,
    *,
    seed: int = 2025,
) -> pd.DataFrame:
    """Create reproducible forecast-like weather inputs for all source hours.

    The UCI weather measurements are normalized: temperature is scaled to
    Celsius using 41 C, humidity to percent, and wind speed to km/h using
    67 km/h. Each day's shared offset makes the forecast errors correlated
    through the day; hourly noise supplies the remaining variation.
    """

    required = {"datetime", "temp", "hum", "windspeed", "weathersit"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Weather source is missing columns: {sorted(missing)}")
    if raw["datetime"].duplicated().any():
        raise ValueError("Weather source timestamps must be unique.")

    observed = raw.loc[
        :, ["datetime", "temp", "hum", "windspeed", "weathersit"]
    ].copy().reset_index(drop=True)
    observed["datetime"] = pd.to_datetime(observed["datetime"])
    observed = observed.set_index("datetime").sort_index()
    full_hours = pd.date_range(
        observed.index.min().floor("h"),
        observed.index.max().ceil("h"),
        freq="h",
    )
    source = observed.reindex(full_hours)
    source.index.name = "datetime"
    source[["temp", "hum", "windspeed"]] = (
        source[["temp", "hum", "windspeed"]]
        .interpolate(method="time")
        .ffill()
        .bfill()
    )
    source["weathersit"] = source["weathersit"].ffill().bfill()
    source = source.reset_index()
    if source[["temp", "hum", "windspeed", "weathersit"]].isna().any().any():
        raise ValueError("Weather source cannot be filled to a complete hourly table.")
    generator = np.random.default_rng(seed)
    result = pd.DataFrame({"datetime": source["datetime"]})
    normalized = {
        "temp_c": source["temp"].to_numpy(dtype=float) * 41.0,
        "humidity_pct": source["hum"].to_numpy(dtype=float) * 100.0,
        "wind_speed_kmh": source["windspeed"].to_numpy(dtype=float) * 67.0,
    }
    scales = {
        "temp_c": (2.0, 0.75, 0.66, 0.0, 41.0),
        "humidity_pct": (10.0, 0.75, 0.66, 0.0, 100.0),
        "wind_speed_kmh": (5.0, 0.75, 0.66, 0.0, 67.0),
    }
    day_values = source["datetime"].dt.normalize()
    groups = source.groupby(day_values, sort=True).indices

    noise_by_measure: dict[str, np.ndarray] = {}
    for measure, (sigma, day_share, hour_share, minimum, maximum) in scales.items():
        noise = np.zeros(len(source), dtype=float)
        for positions in groups.values():
            day_bias = generator.normal(0.0, sigma * day_share)
            hourly_noise = generator.normal(
                0.0,
                sigma * hour_share,
                size=len(positions),
            )
            noise[positions] = day_bias + hourly_noise
        noise_by_measure[measure] = noise
        for level in WEATHER_LEVELS:
            column = f"{measure}_{level}x"
            result[column] = np.clip(
                normalized[measure] + noise * level,
                minimum,
                maximum,
            )

    actual_condition = source["weathersit"].to_numpy(dtype=float)
    day_condition_uniform = {
        day: generator.random()
        for day in day_values.drop_duplicates().sort_values()
    }
    replacements = generator.integers(1, 5, size=len(source))
    replacements = np.where(
        replacements == actual_condition,
        (replacements % 4) + 1,
        replacements,
    )
    for level in WEATHER_LEVELS:
        incorrect = np.array(
            [
                day_condition_uniform[day] < (0.30 * level)
                for day in day_values
            ],
            dtype=bool,
        )
        result[f"weather_condition_{level}x"] = np.where(
            incorrect,
            replacements,
            actual_condition,
        )

    if not np.isfinite(result.drop(columns="datetime").to_numpy(dtype=float)).all():
        raise ValueError("Synthetic weather inputs contain non-finite values.")
    return result


def external_weather_table_for_level(
    weather_table: pd.DataFrame,
    level: int,
) -> pd.DataFrame:
    """Return only the explicit weather inputs for one noise level."""

    columns = weather_features_for_level(level)
    required = {"datetime", *columns}
    missing = required - set(weather_table.columns)
    if missing:
        raise ValueError(f"Assumed-weather table is missing columns: {sorted(missing)}")
    return weather_table.loc[:, ["datetime", *columns]].copy()


def attach_external_inputs(
    features: pd.DataFrame,
    external_inputs: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Join explicitly supplied forecast-time inputs by timestamp."""

    expected = {"datetime", *columns}
    missing = expected - set(external_inputs.columns)
    if missing:
        raise ValueError(f"External input table is missing columns: {sorted(missing)}")
    if external_inputs["datetime"].duplicated().any():
        raise ValueError("External input timestamps must be unique.")
    result = features.merge(
        external_inputs.loc[:, ["datetime", *columns]],
        on="datetime",
        how="left",
        validate="one_to_one",
    )
    if result[list(columns)].isna().any().any():
        raise ValueError("External input table does not cover every forecast row.")
    return result
