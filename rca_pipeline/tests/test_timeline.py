import sys

import numpy as np
import pandas as pd
import pytest

from rca_pipeline import RankingWarning, estimate_start, rank
from rca_pipeline.cli import main
from rca_pipeline.ranking import Candidate, Ranker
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
    with pytest.warns(
        RankingWarning,
        match="estimated at 1700000060 .*pass --start to set it. This estimate is often wrong",
    ):
        estimated = rank(incident())
    assert estimated == rank(incident(), inject_time=BASE + 60)


def test_a_given_start_is_used_without_a_warning(recwarn):
    rank(incident(rows=200, onset=150), inject_time=BASE + 60)
    assert not [w for w in recwarn if w.category is RankingWarning]


@pytest.mark.parametrize("scale", [1, 1000])
def test_shifted_leaders_move_the_start_by_60_seconds(scale, monkeypatch):
    seen = []

    def fake(self, frame, *, inject_time, top_k):
        seen.append(inject_time)
        return [Candidate(f"svc{len(seen)}", 0.0, 1)]

    monkeypatch.setattr(Ranker, "rank", fake)
    frame = incident(scale, rows=200)
    ranker = Ranker.__new__(Ranker)
    assert ranker.shifted_leaders(frame, (BASE + 100) * scale) == {-60: "svc1", 60: "svc2"}
    assert seen == [(BASE + 40) * scale, (BASE + 160) * scale]
    # 5 samples would be left before an earlier start: only the later one is tried.
    assert list(ranker.shifted_leaders(frame, (BASE + 65) * scale)) == [60]
    assert ranker.shifted_leaders(frame.assign(time=np.arange(200)), 100) == {}


@pytest.mark.parametrize("json_output", [False, True])
def test_cli_says_when_the_start_time_matters(json_output, tmp_path, capsys, monkeypatch):
    path = tmp_path / "export.csv"
    incident().to_csv(path, index=False)
    option = ["--json"] if json_output else []
    monkeypatch.setattr(sys, "argv", ["rca", "rank", str(path), "--start", str(BASE + 60), *option])
    first = rank(incident(), inject_time=BASE + 60)[0].service
    for leaders, line in (
        ({-60: first, 60: first}, None),
        ({-60: "other", 60: first}, "start time matters: 60 s earlier puts other first\n"),
        (
            {-60: "a", 60: "b"},
            "start time matters: 60 s earlier puts a first, 60 s later puts b first\n",
        ),
    ):
        monkeypatch.setattr(Ranker, "shifted_leaders", lambda *args, found=leaders: found)
        main()
        captured = capsys.readouterr()
        text = captured.err if json_output else captured.out
        if line is None:
            assert "start time matters" not in captured.out + captured.err
        else:
            assert text.endswith(line)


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
