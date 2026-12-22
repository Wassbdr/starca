import io
import json
import sys

import pandas as pd
import pytest

from rca_pipeline import common, rank
from rca_pipeline.cli import main
from rca_pipeline.common import PINNED_NUMERICS
from rca_pipeline.data import DEMO_CASE, DEMO_FILES, demo_case


@pytest.fixture()
def metrics(tmp_path):
    case = tmp_path / "my_incident"
    case.mkdir()
    frame = pd.DataFrame(
        {"time": range(20), "cart_cpu": [1] * 10 + [7] * 10, "order_cpu": [1] * 20}
    )
    (case / "metrics.json").write_text(
        json.dumps(
            {name: list(zip(frame["time"], frame[name])) for name in ("cart_cpu", "order_cpu")}
        )
    )
    (case / "inject_time.txt").write_text("10\n")
    csv = tmp_path / "export.csv"
    frame.to_csv(csv, index=False)
    return case, csv, frame


def test_input_formats_use_the_same_model(metrics):
    case, csv, frame = metrics
    result = rank(case, top_k=2)
    assert result == rank(case / "metrics.json")
    assert result == rank(csv, inject_time=10)
    assert result == rank(frame, inject_time=10)
    assert {row.service for row in result} == {"cart", "order"}
    assert [row.rank for row in result] == [1, 2]
    assert result[0].score >= result[1].score


def test_cli_json_and_actionable_error(metrics, capsys, monkeypatch):
    case, csv, _ = metrics
    monkeypatch.setattr(sys, "argv", ["rca", "rank", str(case), "--top-k", "1", "--json"])
    main()
    candidates = json.loads(capsys.readouterr().out)
    assert len(candidates) == 1
    assert candidates[0]["service"] == rank(case, top_k=1)[0].service
    # Without a start the CLI estimates it and says so; too few rows still ask for it.
    monkeypatch.setattr(sys, "argv", ["rca", "rank", str(csv), "--json"])
    main()
    captured = capsys.readouterr()
    assert json.loads(captured.out)
    assert "Incident start estimated at 10; pass --start to set it" in captured.err
    pd.read_csv(csv).head(3).to_csv(csv, index=False)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "Set inject_time (--start)" in capsys.readouterr().err


@pytest.mark.parametrize("command,option", [("data", "--suites"), ("bench", "--split")])
def test_cli_subcommand_help(command, option, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["rca", command, "--help"])
    for key, value in PINNED_NUMERICS.items():  # otherwise `rca bench` restarts the interpreter
        monkeypatch.setenv(key, value)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    assert option in capsys.readouterr().out


def test_demo_case_rejects_unverified_cache(tmp_path):
    cache = tmp_path / "demo" / DEMO_CASE
    cache.mkdir(parents=True)
    for name in DEMO_FILES:
        (cache / name).write_text("invalid")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        demo_case(tmp_path)


def test_bench_restarts_once_with_pinned_numerics(monkeypatch):
    calls = []
    monkeypatch.setattr(common.os, "execve", lambda *args: calls.append(args))
    for key in PINNED_NUMERICS:
        monkeypatch.delenv(key, raising=False)
    common.reexec_with_pinned_numerics("rca_pipeline.bench", ["--split", "dev"])
    ((_, argv, env),) = calls
    assert argv[1:] == ["-m", "rca_pipeline.bench", "--split", "dev"]
    assert all(env[key] == value for key, value in PINNED_NUMERICS.items())
    monkeypatch.setattr(common.os, "environ", env)
    common.reexec_with_pinned_numerics("rca_pipeline.bench", [])
    assert len(calls) == 1


def test_cli_version_and_help_explain_every_option(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["rca", "--version"])
    with pytest.raises(SystemExit):
        main()
    assert capsys.readouterr().out.startswith("rca ")
    monkeypatch.setattr(sys, "argv", ["rca", "rank", "--help"])
    with pytest.raises(SystemExit):
        main()
    out = capsys.readouterr().out
    assert "standard input" in out and "Number of services" in out and "example:" in out


def test_cli_reads_standard_input(metrics, capsys, monkeypatch):
    _, csv, _ = metrics
    monkeypatch.setattr(sys, "stdin", io.StringIO(csv.read_text()))
    monkeypatch.setattr(sys, "argv", ["rca", "rank", "-", "--start", "10", "--json"])
    main()
    assert json.loads(capsys.readouterr().out)[0]["service"] == rank(csv, inject_time=10)[0].service


@pytest.mark.parametrize("content", ["", "time,cart_cpu\n"])
def test_cli_empty_export_says_what_to_do(tmp_path, capsys, monkeypatch, content):
    path = tmp_path / "export.csv"
    path.write_text(content)
    for source in (str(path), "-"):
        monkeypatch.setattr(sys, "stdin", io.StringIO(content))
        monkeypatch.setattr(sys, "argv", ["rca", "rank", source, "--start", "10"])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
        assert "holds no readings: supply a header line" in capsys.readouterr().err
