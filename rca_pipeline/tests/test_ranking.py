import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rca_pipeline import rank, ranking, train_re1
from rca_pipeline.bench_data import Case, service_name
from rca_pipeline.bench_sta import incident_logits, prepare
from rca_pipeline.cli import _agreement, main
from rca_pipeline.ranking import DEFAULT_BUNDLE, Ranker


@pytest.fixture()
def frame():
    before, after = [0, 2] * 5, [1] * 9
    return pd.DataFrame(
        {
            "time": range(20),
            "cart_cpu": before + after + [11],  # mean 1, sd 1: largest |z| is 10
            "cart_mem": before + after + [3],  # largest |z| is 2
            "order_cpu": before + after + [0],  # largest |z| is 1
            "user_cpu": [5] * 10 + [50] * 10,  # constant before the start: not scored
        }
    )


def _z(values):
    return (values - values.mean()) / max(values.std(), 1e-6)


def _bundle():
    return torch.load(DEFAULT_BUNDLE, map_location="cpu", weights_only=True)


def test_packaged_constants_are_the_documented_ones():
    bundle = _bundle()
    assert ranking.STAT_WEIGHT == 0.5
    assert train_re1.SEEDS == (7, 42, 123, 1337, 2025)
    assert bundle["seeds"] == list(train_re1.SEEDS)
    assert len(bundle["states"]) == 5
    assert bundle["version"] == train_re1.VERSION == "re1-ensemble5-v2"
    assert Ranker().fingerprint == bundle["fingerprint"]


def test_score_is_model_average_plus_half_the_statistical_score(frame):
    ranker = Ranker()
    sample = prepare(Case(Path("."), "", "", "", ""), frame, 10, "relative")
    assert sample.names == ("cart", "order", "user")
    models = [_z(incident_logits(fitted, sample)[0].numpy()) for fitted in ranker._models]
    assert len(models) == 5
    statistical = _z(np.log1p(np.array([10.0, 1.0, 0.0])))
    expected = np.mean(models, axis=0) + 0.5 * statistical
    got = {c.service: c.score for c in ranker.rank(frame, inject_time=10, top_k=3)}
    assert got == pytest.approx(dict(zip(sample.names, expected)), abs=1e-5)


def test_single_model_bundle_stays_readable(frame, tmp_path):
    old = _bundle()
    old["state"] = old.pop("states")[0]
    del old["seeds"], old["fingerprint"]
    path = tmp_path / "old.pt"
    torch.save(old, path)
    ranker = Ranker(path)
    assert len(ranker._models) == 1
    assert len(ranker.rank(frame, inject_time=10, top_k=3)) == 3


def test_candidates_say_why(frame):
    frame["cart_latency"] = [100, 102] * 5 + [88] * 9 + [89]
    frame["cart_disk_io"] = [0, 2] * 5 + [1] * 9 + [2]
    top = Ranker().rank(frame, inject_time=10, top_k=3)
    by_service = {c.service: c.reasons for c in top}
    assert [r.metric for r in by_service["cart"]] == ["latency", "cpu", "mem"]
    latency, cpu, _ = by_service["cart"]
    assert (latency.before, latency.after, latency.deviation, latency.direction) == (
        101,
        88,
        -13,
        "down",
    )
    assert (cpu.before, cpu.after, cpu.deviation, cpu.direction) == (1, 1, 10, "up")
    assert [(r.metric, r.before, r.peak, r.deviation) for r in by_service["user"]] == [
        ("cpu", 5, 50, None)
    ]
    assert (latency.peak, cpu.peak) == (88, 11)


def test_cli_shows_the_first_reason(frame, tmp_path, capsys, monkeypatch):
    path = tmp_path / "export.csv"
    frame.to_csv(path, index=False)
    monkeypatch.setattr(sys, "argv", ["rca", "rank", str(path), "--inject-time", "10"])
    main()
    out = capsys.readouterr().out
    assert "Why" in out.splitlines()[0]
    assert "cpu 1 -> peak 11 (+10 sd)" in out
    assert "cpu 5 -> peak 50 (flat before)" in out
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--json"])
    main()
    cart = next(c for c in json.loads(capsys.readouterr().out) if c["service"] == "cart")
    assert [r["metric"] for r in cart["reasons"]] == ["cpu", "mem"]
    assert [r["peak"] for r in cart["reasons"]] == [11, 3]


def test_flat_before_metrics_come_last_and_do_not_move_the_scores(frame):
    frame["cart_error"] = [0] * 10 + [0] * 9 + [4]
    with_flat = Ranker().rank(frame, inject_time=10, top_k=3)
    cart = next(c for c in with_flat if c.service == "cart")
    assert [r.metric for r in cart.reasons] == ["cpu", "mem", "error"]
    assert (cart.reasons[-1].deviation, cart.reasons[-1].direction) == (None, "up")
    stat = ranking._statistical_scores(ranking._deviations(frame, 10), ("cart", "order", "user"))
    assert stat == pytest.approx(np.log1p([10.0, 1.0, 0.0]))


def _reference_frame():
    return pd.DataFrame(
        {
            "time": range(10),
            # before: mean 3, population sd sqrt(2); median 3, quartile range 2
            "cart_cpu": [1, 2, 3, 4, 5] + [3, 3, 3, 3, 13],
            # before: mean 2, population sd 4; median 0, quartile range 0 (scaled by 1)
            "order_cpu": [0, 0, 0, 0, 10] + [0, 0, 0, 0, 22],
            # constant after the start, so fse-baro drops it
            "user_cpu": [0, 1, 0, 1, 0] + [90] * 5,
        }
    )


@pytest.mark.parametrize(
    "method,expected",
    [
        ("nsigma", [("cart", 10 / 2**0.5), ("order", 5.0)]),
        ("baro", [("order", 22.0), ("cart", 5.0)]),
    ],
)
def test_reference_methods_match_hand_computed_scores(method, expected):
    result = rank(_reference_frame(), inject_time=5, method=method)
    assert [(c.service, c.rank) for c in result] == [
        (name, place) for place, (name, _) in enumerate(expected, 1)
    ]
    assert [c.score for c in result] == pytest.approx([score for _, score in expected])


def test_reference_methods_read_memory_in_megabytes():
    # Quartile range 0 before the start, so the scale is 1 and the unit decides the score.
    frame = pd.DataFrame({"time": range(7), "cart_mem": [1e6] * 4 + [3e6, 1e6, 4e6]})
    (cart,) = rank(frame, inject_time=5, method="baro")
    assert cart.score == pytest.approx(3.0)


def test_unknown_method_and_unrankable_export():
    with pytest.raises(ValueError, match="sta, nsigma, baro"):
        rank(_reference_frame(), inject_time=5, method="zscore")
    flat = pd.DataFrame({"time": [0, 1], "cart_cpu": [1, 2]})
    with pytest.raises(ValueError, match="use method sta"):
        rank(flat, inject_time=1, method="nsigma")


@pytest.mark.parametrize(
    "first,line", [("cart", "nsigma agrees"), ("order", "nsigma puts cart first: check both")]
)
def test_cli_says_whether_nsigma_agrees(first, line):
    assert _agreement(first, _reference_frame(), 5) == line


def test_cli_agreement_line_and_method_option(tmp_path, capsys, monkeypatch):
    path = tmp_path / "export.csv"
    _reference_frame().to_csv(path, index=False)
    base = ["rca", "rank", str(path), "--inject-time", "5"]
    monkeypatch.setattr(sys, "argv", base)
    main()
    assert capsys.readouterr().out.splitlines()[-1].startswith("nsigma ")
    monkeypatch.setattr(sys, "argv", [*base, "--json"])
    main()
    captured = capsys.readouterr()
    assert isinstance(json.loads(captured.out), list)
    assert captured.err.splitlines()[-1].startswith("nsigma ")  # after the warnings
    monkeypatch.setattr(sys, "argv", [*base, "--method", "baro"])
    main()
    out = capsys.readouterr().out
    assert "nsigma" not in out
    assert out.splitlines()[1].split()[1] == "order"


def test_first_underscore_separates_the_service_from_its_metric():
    assert service_name("cart_container_cpu_usage") == "cart"
    frame = pd.DataFrame(
        {
            "time": range(4),
            "cart_container_cpu": [0, 1, 5, 6],
            "cart_disk_io_time": [0, 1, 0, 1],
            "order_cpu": [0, 1, 0, 1],
        }
    )
    result = rank(frame, inject_time=2)
    assert sorted(c.service for c in result) == ["cart", "order"]
    cart = next(c for c in result if c.service == "cart")
    assert [r.metric for r in cart.reasons] == ["container_cpu", "disk_io_time"]
