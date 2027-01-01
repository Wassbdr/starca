"""Say what in an export makes its ranking less trustworthy than it looks."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from rca_pipeline.bench_data import observation_window
from rca_pipeline.bench_sta import METRIC_ALIASES, METRICS
from rca_pipeline.timeline import RankingWarning, numeric_columns

MIN_SAMPLES = 10
KNOWN_METRICS = {*METRICS, *METRIC_ALIASES, "latency-50", "memory"}


def split_services(columns: list[str]) -> list[str]:
    """Warnings for service names that the first '_' seems to have cut in two."""
    grouped: dict[str, list[str]] = {}
    for name in columns:
        service, _, metric = name.partition("_")
        if "_" in metric:
            grouped.setdefault(service, []).append(metric)
    found = []
    for service, metrics in grouped.items():
        parts = [metric.rsplit("_", 1) for metric in metrics]
        middles = list(dict.fromkeys(middle for middle, _ in parts))
        if len(middles) < 2 or any(last not in KNOWN_METRICS for _, last in parts):
            continue
        examples = ", ".join(f"{service}_{metric}" for metric in metrics[:2])
        renamed = f"{service}-{middles[0]}_{parts[0][1]}"
        found.append(
            f"Warning: {examples} are all filed under the service {service!r}, because the "
            f"first '_' ends the service name. If {middles[0]!r} and {middles[1]!r} are "
            f"services of their own, use hyphens, as in {renamed}."
        )
    return found


def quiet_threshold(comparisons: int) -> float:
    """The gap that pure noise is not expected to reach, in standard deviations.

    For Gaussian noise, P(|z| > t) <= exp(-t*t / 2). Over n readings, the expected
    number beyond t is at most 1/2 when t = sqrt(2 ln(2 n)).
    """
    return float(np.sqrt(2 * np.log(2 * max(comparisons, 1))))


def _nothing_moves(window: pd.DataFrame, cut: float, columns: list[str]) -> str | None:
    values = window[columns].to_numpy(dtype=np.float64)
    mask = window.time.to_numpy() < cut
    before, after = values[mask], values[~mask]
    flat = (before == before[0]).all(axis=0)
    if (after[:, flat] != before[0, flat]).any():
        return None
    gaps = np.abs(after[:, ~flat] - before[:, ~flat].mean(axis=0)) / before[:, ~flat].std(axis=0)
    largest = float(gaps.max()) if gaps.size else 0.0
    threshold = quiet_threshold(gaps.size)
    if largest >= threshold:
        return None
    return (
        f"Warning: nothing moves clearly after the start. The largest gap is {largest:.1f} "
        f"standard deviations, and noise alone can reach {threshold:.1f}: check the start "
        "and the period exported before trusting the order."
    )


def export_warnings(frame: pd.DataFrame, cut: float, rows: int) -> list[str]:
    """Everything worth saying about an export, given the start used to rank it."""
    columns = [name for name in frame.columns if isinstance(name, str) and "_" in name]
    if "time" not in frame or not frame.columns.is_unique or not columns:
        return []  # ranking will say what to fix
    numeric = numeric_columns(frame, ["time", *columns]).replace([np.inf, -np.inf], np.nan)
    found = split_services(columns)
    missing: dict[str, list[bool]] = {}
    for name in columns:
        missing.setdefault(name.split("_", 1)[0], []).append(bool(numeric[name].isna().all()))
    for service, empty in missing.items():
        if all(empty):
            found.append(
                f"Warning: every value of service {service!r} is missing; it is ranked as if "
                "it read 0. Fix its export or remove its columns."
            )
    before = int((numeric["time"] < cut).sum())
    after = int((numeric["time"] >= cut).sum())
    for count, side in ((before, "before"), (after, "from")):
        if 0 < count < MIN_SAMPLES:
            found.append(
                f"Warning: only {count} samples {side} the start; export at least "
                f"{MIN_SAMPLES} on each side for a ranking you can rely on."
            )
    if before and after:
        window = observation_window(numeric, cut, rows)
        kept = [name for name in columns if name in window]
        quiet = _nothing_moves(window, cut, kept) if kept else None
        if quiet:
            found.append(quiet)
    return found


def warn_about_export(frame: pd.DataFrame, cut: float, rows: int) -> None:
    for message in export_warnings(frame, cut, rows):
        warnings.warn(message, RankingWarning, stacklevel=4)
