"""Build the packaged STA ensemble using only the pinned RE1 release.

One training run depends heavily on its seed, so the bundle holds one model per seed in
SEEDS and the ranker averages them. Training restarts with pinned numerics, as `rca bench`
does, so that rebuilding writes the same file.
"""

import argparse
import sys
from pathlib import Path

import torch

from rca_pipeline.bench_data import cases_in, read_window
from rca_pipeline.bench_sta import fit, prepare
from rca_pipeline.common import reexec_with_pinned_numerics, state_fingerprint

ROWS, EPOCHS = 300, 36
SEEDS = (7, 42, 123, 1337, 2025)
VERSION = "re1-ensemble5-v2"


def main() -> None:
    reexec_with_pinned_numerics("rca_pipeline.train_re1", sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(SEEDS),
        help="One model per seed (default: the seeds of the shipped file).",
    )
    parser.add_argument(
        "--exclude-system",
        choices=("ob", "ss", "tt"),
        help="Leave one system out of training, to measure transfer to an unseen system.",
    )
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    default_output = Path(__file__).with_name("re1.pt").resolve()
    changed = seeds != SEEDS or args.exclude_system
    if changed and args.output.resolve() == default_output:
        parser.error("Write an experimental model elsewhere than over the shipped file.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cases = [case for case in cases_in(args.data_root) if case.suite == "re1"]
    if len(cases) != 375:
        parser.error("Supply the complete 375-case pinned RE1 release; run rca data --suites re1.")
    cases = [case for case in cases if case.system != args.exclude_system]
    samples = [prepare(case, *read_window(case, ROWS), "relative") for case in cases]
    fitted = [fit(samples, seed, EPOCHS, "relative") for seed in seeds]
    models = [run.model for run in fitted]
    fingerprint = state_fingerprint(torch.nn.ModuleList(models))
    torch.save(
        {
            "states": [model.state_dict() for model in models],
            "seeds": list(seeds),
            # "relative" scaling is a constant, so every seed shares it.
            "mean": fitted[0].mean,
            "scale": fitted[0].scale,
            "hidden_dim": models[0].hidden_dim,
            "k": models[0].k,
            "rows": ROWS,
            "version": f"{VERSION}-experiment" if changed else VERSION,
            "fingerprint": fingerprint,
        },
        args.output,
    )
    print(f"Wrote {args.output} (RE1, {len(cases)} cases, seeds {seeds}, {fingerprint}).")


if __name__ == "__main__":
    main()
