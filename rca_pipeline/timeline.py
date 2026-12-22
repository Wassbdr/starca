"""Read incident times, and estimate the start of an incident from the metrics alone."""

from __future__ import annotations

import re
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

# How the estimate was chosen, on RE1: the series whose mean and variance break most
# sharply at a time speak for that time.
SHARPEST_SERIES = 5
VARIANCE_FLOOR = 0.02  # in units of the series' variance, so a flat side stays finite
EDGE_ROWS = 15  # a break this close to either end is not measured
MIN_ROWS = 10
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


class RankingWarning(UserWarning):
    """A ranking was returned, but something in the export or the start needs a look."""


def seconds_per_unit(times: np.ndarray) -> float | None:
    """1 for Unix seconds, 0.001 for Unix milliseconds, None for any other clock."""
    typical = float(np.median(np.abs(times)))
    if typical >= 1e11:
        return 0.001
    return 1.0 if typical >= 1e8 else None


def with_epoch_times(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn a `time` column of ISO 8601 dates into Unix seconds; keep any other column."""
    if "time" not in frame or not frame.columns.is_unique:
        return frame
    column = frame["time"]
    if not pd.api.types.is_datetime64_any_dtype(column):
        if pd.api.types.is_numeric_dtype(column) or not ISO_DATE.match(str(column.iloc[:1].sum())):
            return frame
    try:
        stamps = pd.to_datetime(column, utc=True, format="ISO8601")
    except ValueError as exc:
        raise ValueError(
            "Write every value of the time column as an ISO 8601 date, or as a Unix time."
        ) from exc
    seconds = (stamps - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1)
    if seconds.notna().all() and (seconds % 1 == 0).all():
        return frame.assign(time=seconds.astype("int64"))
    return frame.assign(time=seconds)


def numeric_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The columns as numbers, naming the first one that holds text."""
    converted = {}
    for name in columns:
        try:
            converted[name] = pd.to_numeric(frame[name], errors="raise")
        except (TypeError, ValueError) as exc:
            text = frame[name][pd.to_numeric(frame[name], errors="coerce").isna()].dropna()
            found = f", such as {str(text.iloc[0])[:40]!r}" if len(text) else ""
            raise ValueError(
                f"Column {name!r} holds text{found}. Supply numeric timestamps and metric "
                "readings, or remove the column."
            ) from exc
    return pd.DataFrame(converted, index=frame.index)


def _whole(value: float) -> float:
    return int(value) if float(value).is_integer() else float(value)


def parse_start(value: float | str | datetime, times: np.ndarray) -> float:
    """A start time in the units of `times`, from a Unix time or an ISO 8601 date."""
    if not isinstance(value, datetime):
        try:
            number = float(value)
        except ValueError:
            if not ISO_DATE.match(str(value).strip()):
                raise ValueError(
                    f"Give the start as a Unix time or an ISO 8601 date, not {value!r}."
                ) from None
        else:
            if not np.isfinite(number):
                raise ValueError("Give a finite start time.")
            return _whole(number)
    stamp = pd.Timestamp(value.strip() if isinstance(value, str) else value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    unit = seconds_per_unit(times) if len(times) else None
    if unit is None:
        raise ValueError(
            "An ISO 8601 start needs a time column in Unix seconds or milliseconds, or in "
            "ISO dates; give the start in the units of the time column instead."
        )
    return _whole(round((stamp - pd.Timestamp(0, tz="UTC")).total_seconds() / unit, 3))


def describe_time(value: float, times: np.ndarray) -> str:
    """The value, followed by its UTC date when the clock is a Unix one."""
    unit = seconds_per_unit(times)
    if unit is None:
        return f"{value}"
    date = pd.Timestamp(value * unit, unit="s").round("s").isoformat()
    return f"{value} ({date}Z)"


def _break_gains(values: np.ndarray) -> np.ndarray:
    """For each split of each series, the likelihood gained by two Gaussians over one."""
    n = len(values)
    values = (values - np.median(values, axis=0)) / np.maximum(values.std(axis=0), 1e-12)
    k = np.arange(1, n)[:, None]
    sums, squares = np.cumsum(values, axis=0), np.cumsum(values * values, axis=0)
    left = np.maximum(squares[:-1] / k - (sums[:-1] / k) ** 2, 0) + VARIANCE_FLOOR
    right = (squares[-1] - squares[:-1]) / (n - k) - ((sums[-1] - sums[:-1]) / (n - k)) ** 2
    right = np.maximum(right, 0) + VARIANCE_FLOOR
    whole = np.log(values.var(axis=0) + VARIANCE_FLOOR)
    gains = n * whole - k * np.log(left) - (n - k) * np.log(right)
    edge = min(EDGE_ROWS, n // 5)
    gains[:edge] = 0
    gains[n - 1 - edge :] = 0
    return gains


def estimate_start(frame: pd.DataFrame) -> float:
    """Estimate when the incident starts, in the units of the `time` column.

    It is the time at which the five sharpest series change mean or variance most.
    ISO 8601 `time` columns give Unix seconds.
    """
    if "time" not in frame or not frame.columns.is_unique:
        raise ValueError("Supply a 'time' column and unique metric names.")
    frame = with_epoch_times(frame)
    columns = [
        name
        for name in frame.columns
        if isinstance(name, str) and "_" in name and not name.endswith("_latency-50")
    ]
    numeric = numeric_columns(frame, ["time", *columns])
    if not np.isfinite(numeric["time"].to_numpy(dtype=np.float64)).all():
        raise ValueError("Supply finite timestamps.")
    numeric = numeric.sort_values("time").replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    values = numeric[columns].to_numpy(dtype=np.float64)
    values = values[:, (values != values[:1]).any(axis=0)]
    if len(values) < MIN_ROWS or not values.shape[1]:
        raise ValueError(
            f"Estimating the start takes {MIN_ROWS} rows and a metric that moves; "
            "pass --start to set it."
        )
    gains = _break_gains(values)
    top = min(SHARPEST_SERIES, values.shape[1])
    score = np.sort(gains, axis=1)[:, -top:].mean(axis=1)
    return _whole(numeric["time"].to_numpy()[1:][int(np.argmax(score))])


def resolve_start(frame: pd.DataFrame, given: float | str | datetime | None) -> float:
    """The start to rank with: the one given, else the estimate. Warns about either."""
    try:
        estimate = estimate_start(frame)
    except ValueError as exc:
        if given is None:
            raise ValueError(
                f"Set inject_time (--start) to the incident start time. No estimate: {exc}"
            ) from exc
        estimate = None
    try:
        times = pd.to_numeric(frame["time"]).to_numpy(dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        times = np.array([])
    if given is None:
        assert estimate is not None
        warnings.warn(
            f"Incident start estimated at {describe_time(estimate, times)}; pass --start to set it",
            RankingWarning,
            stacklevel=4,
        )
        return estimate
    cut = parse_start(given, times)
    if estimate is None:
        return cut
    unit = seconds_per_unit(times) or 1.0
    step = float(np.median(np.diff(np.unique(times))))
    if abs(estimate - cut) > max(60 / unit, 4 * step):
        warnings.warn(
            f"Warning: the metrics change most at {describe_time(estimate, times)}, far from "
            f"the start given, {describe_time(cut, times)}. Ranking uses the start given. "
            "This estimate is often wrong: check the start only if you are unsure of it.",
            RankingWarning,
            stacklevel=4,
        )
    return cut
