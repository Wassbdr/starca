"""Rank microservice root causes or run the public RCAEval benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from dataclasses import asdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from rca_pipeline.ranking import Candidate, Reason


def _describe(reason: Reason) -> str:
    size = "flat before"
    if reason.deviation is not None:
        digits = 1 if abs(reason.deviation) < 10 else 0
        size = f"{reason.deviation:+.{digits}f} sd"
    return f"{reason.metric} {reason.before:.3g} -> peak {reason.peak:.3g} ({size})"


def _why(candidate: Candidate) -> str:
    """Summarize the most deviated metric and the first that left a flat level."""
    if not candidate.reasons:
        return "-"
    shown = [candidate.reasons[0]]
    shown += [r for r in candidate.reasons[1:] if r.deviation is None][:1]
    return "; ".join(map(_describe, shown))


def _agreement(first: str, frame: pd.DataFrame, cut: float) -> str:
    """Say whether nsigma puts the same service first as sta."""
    from rca_pipeline.ranking import _default_ranker

    try:
        other = _default_ranker().rank(frame, inject_time=cut, top_k=1, method="nsigma")[0].service
    except ValueError:
        return "nsigma ranks no service (no metric varies before and after): check the export"
    return "nsigma agrees" if other == first else f"nsigma puts {other} first: check both"


def _start_matters(first: str, frame: pd.DataFrame, cut: float) -> str | None:
    """Say which service sta puts first if the start moves by 60 s, when it changes."""
    from rca_pipeline.ranking import _default_ranker

    changed = [
        f"{abs(seconds)} s {'earlier' if seconds < 0 else 'later'} puts {service} first"
        for seconds, service in _default_ranker().shifted_leaders(frame, cut).items()
        if service != first
    ]
    return f"start time matters: {', '.join(changed)}" if changed else None


def _read_stdin() -> pd.DataFrame:
    from rca_pipeline.ranking import read_export

    return read_export(sys.stdin)


def _load(source: str, start: str | None) -> tuple[pd.DataFrame, float]:
    """Load the incident and print its warnings on standard error, which keeps JSON clean."""
    from rca_pipeline.ranking import checked_incident
    from rca_pipeline.timeline import RankingWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RankingWarning)
        loaded = checked_incident(_read_stdin() if source == "-" else source, start)
    for item in caught:
        if issubclass(item.category, RankingWarning):
            print(f"rca rank: {item.message}", file=sys.stderr)
    return loaded


EXAMPLES = """example:
  rca rank examples/incident.csv --start 1700000002 --top-k 2
"""


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("starca")
    except PackageNotFoundError:
        return "unknown (not installed; run pip install -e .)"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rca",
        description=__doc__,
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"rca {_version()}",
        help="Print the version and exit.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    rank_parser = commands.add_parser(
        "rank",
        help="Rank services from an RCAEval case or metrics export.",
        description="Rank services from an RCAEval case or metrics export.",
        epilog=EXAMPLES + "  cat incident.csv | rca rank - --start 2023-11-14T22:23:20Z --json\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    rank_parser.add_argument(
        "source",
        metavar="CASE_OR_METRICS",
        help="Case directory, .csv, .json or .parquet file, or - for CSV on standard input.",
    )
    rank_parser.add_argument(
        "--inject-time",
        "--start",
        dest="inject_time",
        metavar="TIME",
        help="Incident start: a Unix time in the units of the time column, or an ISO 8601 "
        "date (UTC if it has no offset). Estimated from the metrics if omitted.",
    )
    rank_parser.add_argument(
        "--top-k", type=int, default=3, help="Number of services to print (default 3)."
    )
    rank_parser.add_argument(
        "--method",
        choices=("sta", "nsigma", "baro"),
        default="sta",
        help="sta: packaged model (default); nsigma, baro: the fse-baro rules.",
    )
    rank_parser.add_argument("--json", action="store_true", help="Emit candidates as JSON.")
    commands.add_parser("bench", help="Run the public benchmark.")
    commands.add_parser("data", help="Download the pinned public dataset.")
    commands.add_parser("export", help="Export an incident from Prometheus to CSV.")
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        from rca_pipeline.bench import main as bench
        from rca_pipeline.common import reexec_with_pinned_numerics

        reexec_with_pinned_numerics("rca_pipeline.cli", sys.argv[1:])

        bench(sys.argv[2:], prog="rca bench")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "data":
        from rca_pipeline.data import main as data

        data(sys.argv[2:], prog="rca data")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "export":
        from rca_pipeline.prom_export import main as export

        export(sys.argv[2:], prog="rca export")
        return
    args = parser.parse_args()
    logging.getLogger("rca_pipeline.model_sta").setLevel(logging.WARNING)
    from rca_pipeline.ranking import _default_ranker

    try:
        frame, cut = _load(args.source, args.inject_time)
        candidates = _default_ranker().rank(
            frame, inject_time=cut, top_k=args.top_k, method=args.method
        )
    except (OSError, TypeError, ValueError, ImportError) as exc:
        rank_parser.exit(2, f"rca rank: {exc}\n")
    notes = []
    if args.method == "sta":
        first = candidates[0].service
        notes = [_agreement(first, frame, cut), _start_matters(first, frame, cut)]
    if args.json:
        print(json.dumps([asdict(candidate) for candidate in candidates], allow_nan=False))
    else:
        print("Rank  Service  Score  Why")
        for candidate in candidates:
            print(
                f"{candidate.rank:>4}  {candidate.service}  {candidate.score:.4f}  "
                f"{_why(candidate)}"
            )
    for note in filter(None, notes):
        # Standard error keeps the JSON output a plain list.
        print(note, file=sys.stderr if args.json else sys.stdout)


if __name__ == "__main__":
    main()
