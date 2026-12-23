"""Measure the estimated start, and the "start time matters" line, on RE2 and RE3.

Run it from the repository on the cases `rca data --source hf --suites re2 re3` downloads:

    python benchmarks/start_time.py --data ~/data/rcaeval/hf

It writes benchmarks/start_time.json, which `compare.py` turns into tables in product.md.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from rca_pipeline.bench_data import Case, cases_in, read_metrics
from rca_pipeline.ranking import Ranker
from rca_pipeline.timeline import estimate_start

# Seconds kept before and after the true start in the cropped files.
CROPS = ((400, 60), (400, 120), (120, 400))
OFFSETS = (0, -120, 120)  # seconds added to the true start given to the ranker
OUTPUT = Path(__file__).with_name("start_time.json")


def first_service(ranker: Ranker, frame: pd.DataFrame, start: float) -> str | None:
    try:
        return ranker.rank(frame, inject_time=start, top_k=1)[0].service
    except ValueError:
        return None


def measure(ranker: Ranker, case: Case) -> dict:
    truth = int((case.path / "inject_time.txt").read_text().split()[0])
    frame = read_metrics(case.path / "metrics.parquet")
    estimate = estimate_start(frame)
    row: dict = {
        "case": case.id,
        "suite": case.suite + case.system,
        "error_s": estimate - truth,
        "hit_estimated": first_service(ranker, frame, estimate) == case.service,
    }
    for before, after in CROPS:
        kept = frame[(frame.time >= truth - before) & (frame.time < truth + after)]
        row[f"crop_{before}_{after}_error_s"] = estimate_start(kept) - truth
    for offset in OFFSETS:
        first = first_service(ranker, frame, truth + offset)
        leaders = ranker.shifted_leaders(frame, truth + offset) if first else {}
        row[f"given_{offset:+d}"] = {
            "hit": first == case.service,
            "line": any(service != first for service in leaders.values()),
            "sides": len(leaders),
        }
    return row


def estimate_table(rows: list[dict]) -> list[str]:
    """The start estimated from the whole file, and from cropped files."""
    lines = [
        "| Cases | n | Within 60 s | Median error | AC@1, estimated start | AC@1, true start |"
        + "".join(f" Within 60 s, {b} s before and {a} s after |" for b, a in CROPS),
        "|---|---:|---:|---:|---:|---:|" + "---:|" * len(CROPS),
    ]
    for name in ("re2", "re3", "all"):
        group = [r for r in rows if name == "all" or r["suite"].startswith(name)]
        error = np.abs([r["error_s"] for r in group])
        cells = [
            name.upper() if name != "all" else "All",
            str(len(group)),
            f"{np.mean(error <= 60):.1%}",
            f"{np.median(error):.0f} s",
            f"{np.mean([r['hit_estimated'] for r in group]):.3f}",
            f"{np.mean([r['given_+0']['hit'] for r in group]):.3f}",
        ]
        for before, after in CROPS:
            cropped = np.abs([r[f"crop_{before}_{after}_error_s"] for r in group])
            cells.append(f"{np.mean(cropped <= 60):.1%}")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def line_table(rows: list[dict]) -> list[str]:
    """How often the line is printed, and AC@1 with and without it."""
    lines = [
        "| Start given | Line printed | AC@1 when printed | AC@1 when not printed | AC@1, all |",
        "|---|---:|---:|---:|---:|",
    ]
    names = {0: "the true start", -120: "120 s before it", 120: "120 s after it"}
    for offset in OFFSETS:
        group = [r[f"given_{offset:+d}"] for r in rows]
        printed = [g["hit"] for g in group if g["line"]]
        silent = [g["hit"] for g in group if not g["line"]]
        lines.append(
            f"| {names[offset]} | {len(printed)} of {len(group)} | "
            f"{np.mean(printed) if printed else float('nan'):.3f} | "
            f"{np.mean(silent) if silent else float('nan'):.3f} | "
            f"{np.mean([g['hit'] for g in group]):.3f} |"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder of RCAEval cases.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    ranker = Ranker()
    rows = []
    for case in cases_in(args.data):
        if case.suite in ("re2", "re3"):
            rows.append(measure(ranker, case))
            if len(rows) % 60 == 0:
                print(len(rows), "cases", flush=True)
    args.output.write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    print("\n".join(estimate_table(rows) + [""] + line_table(rows)))


if __name__ == "__main__":
    main()
