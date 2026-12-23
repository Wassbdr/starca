"""Draw the poster and refresh showcase.json from ranks and scores that were just produced.

make_showcase.sh writes build/{sta,nsigma,baro}.json with `rca rank --json` on the public
case; the scores come from benchmarks/product.json, written by `make compare`.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rca_pipeline.data import DEMO_CASE

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
from compare import TOOLS, bootstrap, means

ROOT_CAUSE = "checkoutservice"
METHODS = (("sta", "starca"), ("nsigma", "Nsigma"), ("baro", "BARO"))
BG, FG, MUTED = "#0d1117", "#e6edf3", "#a3adbc"
GREEN, BLUE = "#40c463", "#58a6ff"


def demo_ranks() -> dict[str, int]:
    """Rank of the injected service for each method, on the demo case."""
    ranks = {}
    for method, name in METHODS:
        ranked = json.loads((OUT / "build" / f"{method}.json").read_text())
        ranks[name] = next(item["rank"] for item in ranked if item["service"] == ROOT_CAUSE)
    return ranks


def scores() -> tuple[dict[str, float], str]:
    """Mean AC@1 of each tool, and the interval of the gap with Nsigma."""
    ranks = json.loads((ROOT / "benchmarks" / "product.json").read_text())["windows"]["300"]
    _, gap, low, high = bootstrap(ranks, "Nsigma")[-1]
    return {tool: means(ranks, tool)[0] for tool in TOOLS}, f"{gap:+.3f} [{low:+.3f}, {high:+.3f}]"


def poster(ac1: dict[str, float], gap: str, destination: Path) -> None:
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    fig.text(0.075, 0.86, "starca", color=BLUE, fontsize=20, weight="bold")
    fig.text(0.075, 0.72, "Find the service that failed.", color=FG, fontsize=43, weight="bold")
    fig.text(
        0.075,
        0.60,
        "Right service first, on 360 public incidents (mean of six suites, true start given)",
        color=MUTED,
        fontsize=17,
    )
    for x, (tool, value) in zip((0.075, 0.39, 0.70), ac1.items()):
        color = GREEN if tool == "starca" else BLUE
        fig.text(x, 0.42, tool, color=color, fontsize=20, weight="bold")
        fig.text(x, 0.27, f"{value:.1%}", color=FG, fontsize=48, weight="bold")
    fig.text(
        0.075,
        0.115,
        f"starca minus Nsigma, 95% interval: {gap}. Not proven. RCAEval RE2 and RE3, make compare.",
        color=MUTED,
        fontsize=14,
    )
    fig.savefig(destination, facecolor=BG)
    plt.close(fig)


def write_showcase(ranks: dict[str, int], ac1: dict[str, float], gap: str) -> None:
    """Replace the measured parts of showcase.json and keep the written ones."""
    path = OUT / "showcase.json"
    data = json.loads(path.read_text())
    data["demo"]["caption"] = (
        "The installed command ranks a public CPU fault, then runs the Nsigma and BARO rules on it."
    )
    data["results"] = [
        {
            "label": "Right service first (AC@1), 360 public incidents, mean of six suites",
            "value": ", ".join(f"{tool} {value:.3f}" for tool, value in ac1.items()),
            "command": "make compare",
            "setup": "RCAEval RE2 and RE3, metrics only, true start, 300 s on each side; "
            f"starca minus Nsigma {gap}, 95% interval",
        },
        {
            "label": "Demo case: rank of the injected service",
            "value": ", ".join(f"{name} {rank}" for name, rank in ranks.items()),
            "command": "make demo",
            "setup": DEMO_CASE,
        },
    ]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    ac1, gap = scores()
    poster(ac1, gap, OUT / "poster.png")
    write_showcase(demo_ranks(), ac1, gap)


if __name__ == "__main__":
    main()
