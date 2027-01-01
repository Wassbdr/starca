"""Score the packaged model against the BARO and Nsigma rules of fse-baro 0.2.2.

The protocol was fixed before any result: the 360 RE2 and RE3 cases, 600 s then 300 s
kept on each side of the true start, the same data and start for every tool, AC@1, AC@3
and Avg@5 per suite, the plain mean of the six suites, and a paired bootstrap with
10,000 draws. It needs `fse-baro==0.2.2` and the cases of
`rca data --source hf --metrics-only --suites re2 re3`.

    make compare RCA_CASES=~/data/rcaeval/hf

Without --bundle it scores the three tools and writes benchmarks/product.json (suite,
case, tool, rank) and benchmarks/product.md. With --bundle it scores another model file,
its single seeds and its ensemble without the statistical score, under the name --label.
The file shipped before the ensemble is scored with its own code, from the repository:

    mkdir old && git archive a0fed23 rca_pipeline | tar -x -C old
    PYTHONPATH=old python benchmarks/compare.py --data CASES --installed --label "previous file"

Another model file:

    python -m rca_pipeline.train_re1 --data-root CASES --seeds 1 2 3 4 5 --output other.pt
    python benchmarks/compare.py --data CASES --bundle other.pt --label "seeds 1 to 5"
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from rca_pipeline import ranking
from rca_pipeline.bench_data import service_name

HERE = Path(__file__).parent
SUITES = ("re2ob", "re2ss", "re2tt", "re3ob", "re3ss", "re3tt")
TOOLS = ("starca", "Nsigma", "BARO")
WINDOWS = (600, 300)
VARIANT_WINDOW = 300
DRAWS = 10_000
CHECK_TOLERANCE = 0.02  # on each suite's AC@1 and Avg@5, for another CPU
MISSED = 99

Tool = Callable[[pd.DataFrame, int], "list[str]"]


def read_case(path: Path, window: int) -> tuple[pd.DataFrame, int]:
    """The frame every tool receives."""
    cut = int((path / "inject_time.txt").read_text().split()[0])
    frame = pd.read_parquet(path / "metrics.parquet").sort_values("time")
    frame = frame.loc[:, ~frame.columns.str.endswith("_latency-50")]
    frame = frame.drop(columns="time.1", errors="ignore")
    frame = frame.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    before, after = frame[frame.time < cut], frame[frame.time >= cut]
    return pd.concat([before.tail(window), after.head(window)]), cut


def reference_tools() -> dict[str, Tool]:
    from importlib.metadata import version

    from baro.root_cause_analysis import nsigma, robust_scorer

    if version("fse-baro") != "0.2.2":
        sys.exit("Install fse-baro==0.2.2, the version the published numbers use.")

    def wrap(method: Callable) -> Tool:
        def run(frame: pd.DataFrame, cut: int) -> list[str]:
            columns = method(frame, inject_time=cut)["ranks"]
            return list(dict.fromkeys(service_name(column) for column in columns))

        return run

    return {"Nsigma": wrap(nsigma), "BARO": wrap(robust_scorer)}


def model_tool(ranker: ranking.Ranker, statistics: bool = True) -> Tool:
    def services(frame: pd.DataFrame, cut: int) -> list[str]:
        return [c.service for c in ranker.rank(frame, inject_time=cut, top_k=5)]

    def without_statistics(frame: pd.DataFrame, cut: int) -> list[str]:
        saved, ranking.STAT_WEIGHT = ranking.STAT_WEIGHT, 0.0
        try:
            return services(frame, cut)
        finally:
            ranking.STAT_WEIGHT = saved

    return services if statistics else without_statistics


def variant_tools(bundle: Path) -> dict[str, Tool]:
    """The ensemble of a model file, the same without statistics, and each seed alone."""
    import torch

    state = torch.load(bundle, map_location="cpu", weights_only=True)
    ensemble = ranking.Ranker(bundle)
    tools = {
        "ensemble": model_tool(ensemble),
        "ensemble, no statistical score": model_tool(ensemble, statistics=False),
    }
    for index, seed in enumerate(state.get("seeds", [])):
        single = ranking.Ranker(bundle)
        single._models = [single._models[index]]
        tools[f"seed {seed} alone"] = model_tool(single)
    return tools


def score(data: Path, pattern: str, window: int, tools: dict[str, Tool]) -> dict:
    """{suite: {tool: {case: rank of the faulty service}}}"""
    ranks: dict = {}
    paths = sorted(p for p in data.glob(pattern) if (p / "metrics.parquet").is_file())
    if not paths:
        sys.exit(f"No case matches {pattern} in {data}.")
    for number, path in enumerate(paths, 1):
        frame, cut = read_case(path, window)
        suite, truth = path.name[:5], service_name(path.name.split("_")[1])
        for name, tool in tools.items():
            try:
                order = tool(frame.copy(), cut)
            except Exception as exc:  # a tool that fails on a case misses it
                order = []
                print(f"FAILED {name} on {path.name}: {exc}", flush=True)
            place = order.index(truth) + 1 if truth in order else MISSED
            ranks.setdefault(suite, {}).setdefault(name, {})[path.name] = place
        if number % 60 == 0:
            print(f"{window} s: {number} of {len(paths)} cases", flush=True)
    return ranks


def merge(into: dict, ranks: dict) -> None:
    for suite, tools in ranks.items():
        for name, cases in tools.items():
            into.setdefault(suite, {}).setdefault(name, {}).update(cases)


def metrics(cases: dict[str, int]) -> tuple[float, float, float]:
    """AC@1, AC@3 and Avg@5 of one suite."""
    ranks = np.array(list(cases.values()))
    avg5 = np.mean([np.mean(ranks <= k) for k in range(1, 6)])
    return float(np.mean(ranks <= 1)), float(np.mean(ranks <= 3)), float(avg5)


def means(ranks: dict, name: str) -> tuple[float, ...] | None:
    """The plain mean of the six suites, or None when one is missing."""
    if any(name not in ranks.get(suite, {}) for suite in SUITES):
        return None
    return tuple(np.mean([metrics(ranks[suite][name]) for suite in SUITES], axis=0))


def bootstrap(ranks: dict, other: str) -> list[tuple[str, float, float, float]]:
    """starca minus another tool in AC@1: (suite, difference, low, high), paired by case."""
    generator = np.random.default_rng(0)
    rows, draws, differences = [], [], []
    for suite in SUITES:
        mine, theirs = ranks[suite]["starca"], ranks[suite][other]
        gap = np.array([float(mine[c] <= 1) - float(theirs[c] <= 1) for c in sorted(mine)])
        sample = gap[generator.integers(0, len(gap), (DRAWS, len(gap)))].mean(axis=1)
        draws.append(sample)
        differences.append(gap.mean())
        rows.append((suite, gap.mean(), *np.quantile(sample, (0.025, 0.975))))
    mean = np.mean(draws, axis=0)
    rows.append(("mean", float(np.mean(differences)), *np.quantile(mean, (0.025, 0.975))))
    return rows


def main_tables(windows: dict) -> list[str]:
    lines: list[str] = []
    for window in WINDOWS:
        ranks = windows[str(window)]
        lines += [
            f"## {window} s on each side",
            "",
            "Each cell is AC@1 / AC@3 / Avg@5.",
            "",
            "| Suite | Cases | starca | Nsigma | BARO |",
            "|---|---:|---:|---:|---:|",
        ]
        for suite in SUITES:
            cells = [" / ".join(f"{v:.3f}" for v in metrics(ranks[suite][t])) for t in TOOLS]
            count = len(ranks[suite]["starca"])
            lines.append(f"| {suite} | {count} | " + " | ".join(cells) + " |")
        cells = []
        for tool in TOOLS:
            values = means(ranks, tool)
            assert values is not None
            cells.append(" / ".join(f"{v:.3f}" for v in values))
        total = sum(len(ranks[suite]["starca"]) for suite in SUITES)
        lines.append(
            f"| **Mean of the suites** | {total} | **"
            + "** | ".join(cells[:1])
            + "** | "
            + " | ".join(cells[1:])
            + " |"
        )
        lines += [
            "",
            "starca minus each rule in AC@1, with a 95% bootstrap interval:",
            "",
            "| Suite | starca - Nsigma | starca - BARO |",
            "|---|---:|---:|",
        ]
        for one, two in zip(bootstrap(ranks, "Nsigma"), bootstrap(ranks, "BARO")):
            cells = [f"{d:+.3f} [{low:+.3f}, {high:+.3f}]" for _, d, low, high in (one, two)]
            lines.append(f"| {one[0]} | " + " | ".join(cells) + " |")
        behind = [
            f"{suite} against {other} ({metrics(ranks[suite]['starca'])[0]:.3f} against "
            f"{metrics(ranks[suite][other])[0]:.3f})"
            for suite in SUITES
            for other in ("Nsigma", "BARO")
            if metrics(ranks[suite]["starca"])[0] < metrics(ranks[suite][other])[0]
        ]
        lines += ["", f"Suites where starca has the lower AC@1: {'; '.join(behind) or 'none'}.", ""]
    return lines


def variant_table(windows: dict, variants: dict) -> list[str]:
    lines = [
        f"## Other model files, {VARIANT_WINDOW} s on each side",
        "",
        "Each cell is AC@1 / Avg@5. Every row but the rules and the previous file uses the same",
        "statistical score as the shipped model, unless it says otherwise.",
        "",
        "| Model | " + " | ".join(SUITES) + " | Mean |",
        "|---|" + "---:|" * (len(SUITES) + 1),
    ]

    def row(label: str, ranks: dict, name: str) -> None:
        overall = means(ranks, name)
        if overall is None:
            return
        cells = [metrics(ranks[suite][name]) for suite in SUITES]
        values = [f"{c[0]:.3f} / {c[2]:.3f}" for c in cells]
        values.append(f"{overall[0]:.3f} / {overall[2]:.3f}")
        lines.append(f"| {label} | " + " | ".join(values) + " |")

    row("Nsigma", windows[str(VARIANT_WINDOW)], "Nsigma")
    for label, ranks in variants.items():
        names = list(dict.fromkeys(name for suite in ranks.values() for name in suite))
        for name in names:
            row(label if name == "ensemble" else f"{label}: {name}", ranks, name)
    return lines + [""]


HISTORY = """## History of the shipped file

- The file shipped before this one scored higher on these cases than a new training run of
  the same code tends to. It was a favourable draw: `make bundle` did not give it back. It
  was replaced by the mean of five seeds plus a statistical score, which `make bundle`
  rebuilds. Its scores are in the table above as "previous file".
- A single seed is not a reliable model: see the rows of the seeds alone.
- The form and the weight of the statistical score were chosen on RE1 only.
- RE2 and RE3 were not untouched: the project had already compared two STA variants on
  them, and one of them (`ratio`) was dropped for doing worse on RE2.
"""


def render(product: dict, start_rows: list[dict] | None) -> str:
    lines = [
        "# The shipped model on public incidents",
        "",
        "Written by `benchmarks/compare.py` (`make compare`); do not edit by hand. The tools",
        "are the packaged model, through `rca_pipeline`, and the `nsigma` and `robust_scorer`",
        "rules of `fse-baro` 0.2.2. All receive the same metrics and the true start. RE1 is",
        "left out: the model is trained on it.",
        "",
    ]
    lines += main_tables(product["windows"])
    if product.get("variants"):
        lines += variant_table(product["windows"], product["variants"])
        lines += HISTORY.splitlines() + [""]
        lines += [
            "To rebuild a row, train the model file and score it:",
            "",
            "```sh",
            "python -m rca_pipeline.train_re1 --data-root CASES --seeds 1 2 3 4 5 --output m.pt",
            'python benchmarks/compare.py --data CASES --bundle m.pt --label "seeds 1 to 5"',
            "# the system under test left out of training: ob here, then ss and tt",
            "python -m rca_pipeline.train_re1 --data-root CASES --exclude-system ob --output m.pt",
            "python benchmarks/compare.py --data CASES --bundle m.pt \\",
            "    --label \"tested system left out\" --cases 're[23]ob_*'",
            "```",
            "",
        ]
    if start_rows:
        from start_time import estimate_table, line_table

        lines += [
            "## When no start time is given",
            "",
            "`benchmarks/start_time.py`, on the whole files of the same cases. AC@1 here is over",
            "cases, not a mean of suites.",
            "",
            *estimate_table(start_rows),
            "",
            "## The `start time matters` line",
            "",
            "`rca rank` also ranks with the start 60 s earlier and 60 s later, and prints this",
            "line when the first service changes.",
            "",
            *line_table(start_rows),
            "",
        ]
    return "\n".join(lines)


def check(published: dict, ranks: dict, window: int) -> list[str]:
    """Compare the suites just scored with the published ranks of the same cases."""
    problems = []
    for suite, tools in ranks.items():
        for name, cases in tools.items():
            known = published[str(window)][suite][name]
            expected = metrics({case: known[case] for case in cases})
            got = metrics(cases)
            changed = sum(cases[case] != known[case] for case in cases)
            print(
                f"{window} s {suite} {name}: AC@1 {got[0]:.3f} (published {expected[0]:.3f}), "
                f"{changed} of {len(cases)} ranks differ"
            )
            if max(abs(got[0] - expected[0]), abs(got[2] - expected[2])) > CHECK_TOLERANCE:
                problems.append(f"{window} s {suite} {name}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, help="Folder of RCAEval cases.")
    parser.add_argument("--cases", default="re[23]*_*", help="Glob on case folder names.")
    parser.add_argument("--bundle", type=Path, help="Score this model file instead.")
    parser.add_argument("--label", help="Name of the --bundle or --installed row in the tables.")
    parser.add_argument(
        "--installed",
        action="store_true",
        help="Score the rca_pipeline this Python imports, such as an older checkout, as --label.",
    )
    parser.add_argument("--output", type=Path, default=HERE / "product.json")
    parser.add_argument(
        "--check", action="store_true", help="Compare with --output; write nothing."
    )
    parser.add_argument("--render", action="store_true", help="Only rewrite product.md.")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    product = json.loads(args.output.read_text()) if args.output.is_file() else {}
    if not args.render:
        if args.data is None:
            parser.error("--data is required.")
        if args.installed:
            if not args.label:
                parser.error("--installed needs --label.")
            tool = {"ensemble": model_tool(ranking.Ranker())}
            ranks = score(args.data, args.cases, VARIANT_WINDOW, tool)
            merge(product.setdefault("variants", {}).setdefault(args.label, {}), ranks)
        elif args.bundle:
            if not args.label:
                parser.error("--bundle needs --label.")
            ranks = score(args.data, args.cases, VARIANT_WINDOW, variant_tools(args.bundle))
            merge(product.setdefault("variants", {}).setdefault(args.label, {}), ranks)
        else:
            tools = {"starca": model_tool(ranking.Ranker()), **reference_tools()}
            problems = []
            for window in WINDOWS:
                ranks = score(args.data, args.cases, window, tools)
                if args.check:
                    problems += check(product["windows"], ranks, window)
                else:
                    merge(product.setdefault("windows", {}).setdefault(str(window), {}), ranks)
            if args.check:
                if problems:
                    sys.exit(f"Differs from {args.output}: {', '.join(problems)}")
                return
            # The shipped model's own seeds and statistics, for the second table.
            ranks = score(
                args.data, args.cases, VARIANT_WINDOW, variant_tools(ranking.DEFAULT_BUNDLE)
            )
            merge(product.setdefault("variants", {}).setdefault("shipped file", {}), ranks)
        args.output.write_text(json.dumps(product, separators=(",", ":"), sort_keys=False) + "\n")
    if all(means(product.get("windows", {}).get(str(w), {}), t) for w in WINDOWS for t in TOOLS):
        start = args.output.with_name("start_time.json")
        rows = json.loads(start.read_text()) if start.is_file() else None
        report = args.output.with_suffix(".md")
        report.write_text(render(product, rows))
        print(f"Wrote {report}")


if __name__ == "__main__":
    main()
