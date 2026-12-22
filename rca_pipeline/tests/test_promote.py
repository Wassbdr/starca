import sys
from types import SimpleNamespace

import pytest

from rca_pipeline import promote


class Registry:
    """The part of MlflowClient the gate uses."""

    def __init__(self, **scores):
        self.versions = {alias: str(number) for number, alias in enumerate(scores, 1)}
        self.scores = {self.versions[alias]: score for alias, score in scores.items()}
        self.moves = []

    def get_model_version_by_alias(self, model, alias):
        if alias not in self.versions:
            raise LookupError(alias)
        return SimpleNamespace(version=self.versions[alias], run_id=self.versions[alias])

    def get_run(self, run_id):
        return SimpleNamespace(data=SimpleNamespace(metrics={"mrr_mean": self.scores[run_id]}))

    def set_registered_model_alias(self, model, alias, version):
        self.moves.append((model, alias, version))


def gate(monkeypatch, registry, *options):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.invalid")
    monkeypatch.setitem(sys.modules, "mlflow", SimpleNamespace(MlflowClient=lambda: registry))
    return promote.main(["--model", "m", *options])


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("challenger,passes", [(0.9, True), (0.7, False), (0.8, True)])
def test_gate_moves_the_alias_only_when_it_passes_and_is_told_to(
    monkeypatch, challenger, passes, apply
):
    registry = Registry(challenger=challenger, champion=0.8)
    code = gate(monkeypatch, registry, *(["--apply"] if apply else []))
    assert code == (0 if passes else 1)
    assert registry.moves == ([("m", "champion", "1")] if passes and apply else [])


def test_min_delta_holds_an_equal_challenger(monkeypatch):
    registry = Registry(challenger=0.8, champion=0.8)
    assert gate(monkeypatch, registry, "--min-delta", "0.01", "--apply") == 1
    assert registry.moves == []


def test_first_champion_and_no_challenger(monkeypatch):
    registry = Registry(challenger=0.5)
    assert gate(monkeypatch, registry, "--apply") == 0
    assert registry.moves == [("m", "champion", "1")]
    with pytest.raises(SystemExit, match="No challenger"):
        gate(monkeypatch, Registry(champion=0.5))


def test_tracking_uri_is_required(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(SystemExit, match="MLFLOW_TRACKING_URI"):
        promote.main([])
