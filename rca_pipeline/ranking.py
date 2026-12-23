"""Rank services in a metrics export using the packaged RE1 ensemble.

The score of a service is the mean over the packaged models of their standardized STA
scores, plus STAT_WEIGHT times a standardized statistical score: log1p of the largest
|z| its metrics reach after the incident start.

The nsigma and baro methods follow `nsigma` and `robust_scorer` of fse-baro 0.2.2
(https://github.com/phamquiluan/baro, MIT License, Copyright (c) 2024 Luan Pham): per
metric, the largest signed score after the start, scaled on the period before it.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import TextIO

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler, StandardScaler

from rca_pipeline.bench_data import (
    Case,
    candidates,
    observation_window,
    read_metrics,
    service_name,
)
from rca_pipeline.bench_sta import METRICS, FittedSTA, Incident, incident_logits, prepare
from rca_pipeline.checks import MIN_SAMPLES, warn_about_export
from rca_pipeline.common import state_fingerprint
from rca_pipeline.model_sta import SelectThenAnalyze
from rca_pipeline.timeline import (
    numeric_columns,
    resolve_start,
    seconds_per_unit,
    with_epoch_times,
)

DEFAULT_BUNDLE = Path(__file__).with_name("re1.pt")
STAT_WEIGHT = 0.5
MAX_REASONS = 3
METHODS = ("sta", "nsigma", "baro")
START_SHIFT_SECONDS = 60


@dataclass(frozen=True)
class Reason:
    """How one metric moved: medians on each side of the start and its farthest reading."""

    metric: str
    before: float
    after: float
    # Farthest reading after the start, in standard deviations of the period before;
    # None when the metric was flat before the start, which leaves no scale.
    deviation: float | None
    direction: str  # "up" or "down"
    peak: float  # the farthest reading after the start


@dataclass(frozen=True)
class Candidate:
    service: str
    score: float
    rank: int
    reasons: tuple[Reason, ...] = ()


def _standardize(scores: np.ndarray) -> np.ndarray:
    return (scores - scores.mean()) / max(scores.std(), 1e-6)


def _deviations(window: pd.DataFrame, cut: float) -> dict[str, Reason]:
    """Describe, per column, each metric that moved after the cut.

    A metric that varies on both sides of the cut gets a deviation. One that was flat
    before it and then left that level gets none, and does not count in the score.
    """
    columns = [name for name in window.columns if "_" in name]
    values = window[columns].to_numpy(dtype=np.float64)
    mask = window.time.to_numpy() < cut
    before, after = values[mask], values[~mask]
    flat = (before == before[0]).all(axis=0)
    measured = ~flat & (after != after[0]).any(axis=0)
    moved = flat & (after != before[0]).any(axis=0)
    spread = before.std(axis=0)
    centre = np.where(flat, before[0], before.mean(axis=0))
    offsets = (after - centre) / np.where(measured, spread, 1)
    rows, order = np.abs(offsets).argmax(axis=0), np.arange(len(columns))
    peaks, readings = offsets[rows, order], after[rows, order]
    medians = zip(np.median(before, axis=0), np.median(after, axis=0))
    return {
        name: Reason(
            # A merged "-db" column keeps its full name, so that it stays identifiable.
            name.removeprefix(f"{service_name(name)}_"),
            float(low),
            float(high),
            float(offset) if measurable else None,
            "up" if offset > 0 else "down",
            float(reading),
        )
        for name, (low, high), offset, reading, measurable, keep in zip(
            columns, medians, peaks, readings, measured, measured | moved
        )
        if keep
    }


def _statistical_scores(deviations: dict[str, Reason], names: tuple[str, ...]) -> np.ndarray:
    strongest = dict.fromkeys(names, 0.0)
    for column, reason in deviations.items():
        if reason.deviation is None:
            continue
        service = service_name(column)
        strongest[service] = max(strongest[service], abs(reason.deviation))
    return np.log1p(np.array([strongest[name] for name in names]))


def _reasons(deviations: dict[str, Reason], service: str) -> tuple[Reason, ...]:
    """The most deviated metrics, then those that left a flat level, MAX_REASONS of each."""
    mine = [reason for column, reason in deviations.items() if service_name(column) == service]
    measured = sorted(
        (r for r in mine if r.deviation is not None),
        key=lambda r: abs(r.deviation or 0.0),
        reverse=True,
    )
    flat = sorted(
        (r for r in mine if r.deviation is None),
        key=lambda r: abs(r.peak - r.before) / abs(r.before) if r.before else np.inf,
        reverse=True,
    )
    return (*measured[:MAX_REASONS], *flat[:MAX_REASONS])


def _reference_scores(
    window: pd.DataFrame, cut: float, scaler: type[StandardScaler] | type[RobustScaler]
) -> dict[str, float]:
    """Order services as fse-baro does, with each one's largest column score."""
    mask = window.time.to_numpy() < cut
    halves = []
    for half in (window[mask], window[~mask]):
        half = half.drop(columns="time")
        half = half.loc[:, (half != half.iloc[0]).any()]
        # fse-baro reads memory in MB, which matters when a scaler falls back to 1.
        halves.append(
            half.apply(lambda column: column / 1e6 if column.name.endswith("_mem") else column)
        )
    before, after = halves
    columns = {}
    for name in before.columns.intersection(after.columns, sort=False):
        fitted = scaler().fit(before[name].to_numpy().reshape(-1, 1))
        columns[name] = float(fitted.transform(after[name].to_numpy().reshape(-1, 1)).max())
    services: dict[str, float] = {}
    for name in sorted(columns, key=columns.__getitem__, reverse=True):
        services.setdefault(service_name(name), columns[name])
    return services


class Ranker:
    def __init__(self, bundle: Path = DEFAULT_BUNDLE) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="TypedStorage is deprecated.*", module=r"torch\._utils"
            )
            state = torch.load(bundle, map_location="cpu", weights_only=True)
        # Bundles built before the ensemble hold one model under "state".
        states = state.get("states") or [state["state"]]
        self._models = [self._load(weights, state) for weights in states]
        self.fingerprint = state_fingerprint(
            torch.nn.ModuleList([fitted.model for fitted in self._models])
        )
        self._lock = Lock()
        self.version: str = state["version"]
        self.rows: int = state["rows"]

    @staticmethod
    def _load(weights: dict, bundle: dict) -> FittedSTA:
        model = SelectThenAnalyze(
            num_features=len(METRICS), hidden_dim=bundle["hidden_dim"], k=bundle["k"]
        )
        model.load_state_dict(weights)
        model.eval()
        edges = torch.empty((2, 0), dtype=torch.long)
        return FittedSTA(model, edges, bundle["mean"], bundle["scale"])

    def _model_scores(self, sample: Incident) -> np.ndarray:
        with self._lock:
            logits = [incident_logits(fitted, sample)[0].numpy() for fitted in self._models]
        return np.mean([_standardize(values) for values in logits], axis=0)

    def rank(
        self, frame: pd.DataFrame, *, inject_time: float, top_k: int = 3, method: str = "sta"
    ) -> list[Candidate]:
        if method not in METHODS:
            raise ValueError(f"Set method to one of: {', '.join(METHODS)}.")
        if top_k < 1:
            raise ValueError("Set top_k to a positive integer.")
        if "time" not in frame or not frame.columns.is_unique:
            raise ValueError("Supply a 'time' column and unique metric names.")
        if not all(isinstance(name, str) for name in frame.columns):
            raise ValueError("Use string column names of the form service_metric.")

        numeric = numeric_columns(frame, ["time", *(n for n in frame.columns if "_" in n)])
        if not np.isfinite(numeric["time"].to_numpy()).all():
            raise ValueError("Supply finite timestamps in the same units as inject_time.")
        window = observation_window(numeric, inject_time, self.rows)
        if not candidates(window):
            raise ValueError(
                "Add at least one metric column named service_metric, such as checkout_cpu."
            )
        deviations = _deviations(window, inject_time)
        if method == "sta":
            scores = self._sta_scores(window, inject_time, deviations)
        else:
            scaler = StandardScaler if method == "nsigma" else RobustScaler
            scores = _reference_scores(window, inject_time, scaler)
            if not scores:
                raise ValueError(
                    "No metric varies both before and after the start; "
                    "use method sta or export a longer period."
                )
        return [
            Candidate(service, score, place, _reasons(deviations, service))
            for place, (service, score) in enumerate(list(scores.items())[:top_k], 1)
        ]

    def shifted_leaders(self, frame: pd.DataFrame, cut: float) -> dict[int, str]:
        """The service sta puts first with the start 60 s earlier (-60) and later (60).

        A side is left out when it would keep fewer than MIN_SAMPLES samples before or
        from the moved start. Nothing is returned when the time column is not in Unix
        seconds or milliseconds, since 60 s then has no known length.
        """
        times = pd.to_numeric(frame["time"]).to_numpy(dtype=np.float64)
        unit = seconds_per_unit(times)
        if unit is None:
            return {}
        leaders = {}
        for seconds in (-START_SHIFT_SECONDS, START_SHIFT_SECONDS):
            moved = cut + seconds / unit
            before = int((times < moved).sum())
            if min(before, len(times) - before) >= MIN_SAMPLES:
                leaders[seconds] = self.rank(frame, inject_time=moved, top_k=1)[0].service
        return leaders

    def _sta_scores(
        self, window: pd.DataFrame, cut: float, deviations: dict[str, Reason]
    ) -> dict[str, float]:
        """Scores of every service, best first."""
        sample = prepare(Case(Path("."), "", "", "", ""), window, cut, "relative")
        statistical = _standardize(_statistical_scores(deviations, sample.names))
        scores = self._model_scores(sample) + STAT_WEIGHT * statistical
        order = np.argsort(-scores, kind="stable")
        return {sample.names[i]: float(scores[i]) for i in order}


@lru_cache(maxsize=1)
def _default_ranker() -> Ranker:
    return Ranker()


EMPTY_EXPORT = (
    "The export holds no readings: supply a header line with a time column and service_metric "
    "columns, then one row per timestamp. Check the query and the period you exported."
)


def read_export(source: Path | TextIO) -> pd.DataFrame:
    """Read a metrics file, or CSV from a stream, and reject an empty one."""
    try:
        frame = read_metrics(source) if isinstance(source, Path) else pd.read_csv(source)
    except pd.errors.EmptyDataError:
        raise ValueError(EMPTY_EXPORT) from None
    if frame.empty:
        raise ValueError(EMPTY_EXPORT)
    return frame


def load_incident(
    source: str | Path | pd.DataFrame, inject_time: float | str | datetime | None = None
) -> tuple[pd.DataFrame, float]:
    """Read the metrics of a case directory, file, or DataFrame, and its start time.

    Without a start, given or in an adjacent inject_time.txt, it is estimated.
    """
    if isinstance(source, pd.DataFrame):
        if source.empty:
            raise ValueError(EMPTY_EXPORT)
        frame = source
    else:
        path = Path(source)
        if path.is_dir():
            path = next(
                (
                    path / name
                    for name in ("metrics.parquet", "metrics.json", "data.csv", "metrics.csv")
                    if (path / name).is_file()
                ),
                path / "metrics.json",
            )
        if not path.is_file():
            raise ValueError(f"No metrics at {path}. Pass a case directory, metrics.json, or CSV.")
        if inject_time is None:
            sidecar = path.with_name("inject_time.txt")
            if sidecar.is_file():
                words = sidecar.read_text().split()
                if not words:
                    raise ValueError(
                        f"Write a Unix time or ISO 8601 date to {sidecar} or set inject_time."
                    )
                inject_time = words[0]
        frame = read_export(path)
    frame = with_epoch_times(frame)
    return frame, resolve_start(frame, inject_time)


def checked_incident(
    source: str | Path | pd.DataFrame, inject_time: float | str | datetime | None = None
) -> tuple[pd.DataFrame, float]:
    """load_incident, with a RankingWarning for whatever weakens the ranking."""
    frame, cut = load_incident(source, inject_time)
    warn_about_export(frame, cut, _default_ranker().rows)
    return frame, cut


def rank(
    source: str | Path | pd.DataFrame,
    *,
    inject_time: float | str | datetime | None = None,
    top_k: int = 3,
    method: str = "sta",
) -> list[Candidate]:
    """Rank services from a case directory, metrics file, or DataFrame.

    inject_time is a number in the units of the time column, or an ISO 8601 date
    (UTC without an offset) when that column is in Unix seconds, milliseconds or
    ISO dates. Case directories and files with an adjacent inject_time.txt can omit
    it; otherwise it is estimated with estimate_start, with a RankingWarning.
    method is "sta" (the packaged ensemble), "nsigma" or "baro".
    Scores order candidates within this incident; they are not probabilities.
    """
    frame, cut = checked_incident(source, inject_time)
    return _default_ranker().rank(frame, inject_time=cut, top_k=top_k, method=method)
