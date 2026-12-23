"""The published tables: metrics, pairing, and the check CI runs against them."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "compare.py"
spec = importlib.util.spec_from_file_location("compare", SCRIPT)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def suites(starca, nsigma, baro):
    ranks = {"starca": starca, "Nsigma": nsigma, "BARO": baro}
    return {
        suite: {tool: {f"{suite}_{i}": r for i, r in enumerate(rs)} for tool, rs in ranks.items()}
        for suite in compare.SUITES
    }


def test_metrics_by_hand():
    # ranks 1, 2, 4 and a miss: hits at k=1..5 are 1, 2, 2, 3, 3 of 4
    got = compare.metrics({"a": 1, "b": 2, "c": 4, "d": compare.MISSED})
    assert got == pytest.approx((0.25, 0.5, (1 + 2 + 2 + 3 + 3) / 20))


def test_the_mean_needs_the_six_suites():
    ranks = suites([1, 1], [1, 2], [2, 2])
    assert compare.means(ranks, "Nsigma")[0] == 0.5
    del ranks["re3tt"]
    assert compare.means(ranks, "Nsigma") is None


def test_the_bootstrap_is_paired_by_case():
    # one more hit out of four in every suite, always on the same case
    rows = compare.bootstrap(suites([1, 1, 1, 2], [1, 1, 2, 2], [9] * 4), "Nsigma")
    name, gap, low, high = rows[-1]
    assert (name, gap) == ("mean", 0.25)
    assert 0 <= low < gap < high <= 1
    same = compare.bootstrap(suites([1, 2], [1, 2], [1, 2]), "Nsigma")[-1]
    assert same[1:] == (0, 0, 0)


def test_the_report_names_the_suites_it_loses():
    ranks = suites([1, 1], [1, 2], [2, 2])
    ranks["re2tt"]["starca"] = dict.fromkeys(ranks["re2tt"]["starca"], 2)
    report = "\n".join(compare.main_tables({"600": ranks, "300": ranks}))
    assert "lower AC@1: re2tt against Nsigma (0.000 against 0.500)." in report


def test_check_reports_a_changed_score(capsys):
    published = {"300": suites([1, 1], [1, 2], [2, 2])}
    now = {"re2ob": {"starca": {"re2ob_0": 1, "re2ob_1": 1}}}
    assert compare.check(published, now, 300) == []
    now["re2ob"]["starca"]["re2ob_1"] = 3
    assert compare.check(published, now, 300) == ["300 s re2ob starca"]
    assert "1 of 2 ranks differ" in capsys.readouterr().out


def test_a_failing_tool_misses_the_case(tmp_path):
    pytest.importorskip("pyarrow")
    case = tmp_path / "re2ob_cart_cpu_1"
    case.mkdir()
    times = np.arange(20)
    pd.DataFrame({"time": times, "cart_cpu": times, "cart_latency-50": times}).to_parquet(
        case / "metrics.parquet"
    )
    (case / "inject_time.txt").write_text("10")
    seen = []

    def good(frame, cut):
        seen.append((list(frame.columns), len(frame), cut))
        return ["other", "cart"]

    def bad(frame, cut):
        raise ValueError("no")

    got = compare.score(tmp_path, "re2*", 5, {"good": good, "bad": bad})
    assert got == {"re2ob": {"good": {case.name: 2}, "bad": {case.name: compare.MISSED}}}
    assert seen == [(["time", "cart_cpu"], 10, 10)]
