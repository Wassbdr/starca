import sys

import numpy as np
import pandas as pd
import pytest

from rca_pipeline import RankingWarning, estimate_start, rank
from rca_pipeline.cli import main
from rca_pipeline.timeline import parse_start

BASE = 1700000000


def incident(scale=1, iso=False, onset=60, rows=100):
    noise = np.random.default_rng(0).normal(0, 1, (rows, 3))
    noise[onset:, :2] += 8
    times = BASE + np.arange(rows)
    frame = pd.DataFrame(noise, columns=["cart_cpu", "cart_mem", "order_cpu"])
    if iso:
        frame.insert(0, "time", pd.to_datetime(times, unit="s").strftime("%Y-%m-%dT%H:%M:%SZ"))
    else:
        frame.insert(0, "time", times * scale)
    return frame


@pytest.mark.parametrize("scale,iso", [(1, False), (1000, False), (1, True)])
def test_estimate_finds_the_break_in_every_clock(scale, iso):
    assert estimate_start(incident(scale, iso)) == (BASE + 60) * scale


@pytest.mark.parametrize(
    "text", ["2023-11-14T22:14:20Z", "2023-11-14T23:14:20+01:00", "2023-11-14 22:14:20"]
)
def test_iso_start_means_the_same_instant_as_unix(text):
    assert parse_start(text, np.array([BASE])) == BASE + 60
    assert parse_start(text, np.array([BASE * 1000])) == (BASE + 60) * 1000
    for frame in (incident(), incident(iso=True)):
        assert rank(frame, inject_time=text) == rank(frame, inject_time=BASE + 60)


def test_bad_starts_say_what_to_give():
    with pytest.raises(ValueError, match="Unix time or an ISO 8601"):
        parse_start("yesterday", np.array([BASE]))
    with pytest.raises(ValueError, match="units of the time column"):
        parse_start("2023-11-14", np.arange(20))


def test_missing_start_is_estimated_and_said():
    with pytest.warns(RankingWarning, match="estimated at 1700000060 .*pass --start to set it"):
        estimated = rank(incident())
    assert estimated == rank(incident(), inject_time=BASE + 60)


def test_far_start_warns_and_is_still_used(recwarn):
    rank(incident(), inject_time=BASE + 61)
    assert not [w for w in recwarn if w.category is RankingWarning]
    with pytest.warns(RankingWarning, match="far from the start given"):
        rank(incident(rows=200, onset=150), inject_time=BASE + 60)


def test_cli_start_is_the_other_name(tmp_path, capsys, monkeypatch):
    path = tmp_path / "export.csv"
    incident(iso=True).to_csv(path, index=False)
    outputs = []
    for option in (["--start", "2023-11-14T22:14:20Z"], ["--inject-time", str(BASE + 60)], []):
        monkeypatch.setattr(sys, "argv", ["rca", "rank", str(path), *option])
        main()
        outputs.append(capsys.readouterr())
    assert outputs[0].out == outputs[1].out == outputs[2].out
    assert outputs[0].err == ""
    assert outputs[2].err.startswith("rca rank: Incident start estimated at 1700000060")
