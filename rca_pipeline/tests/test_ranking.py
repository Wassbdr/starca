from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rca_pipeline import ranking, train_re1
from rca_pipeline.bench_data import Case
from rca_pipeline.bench_sta import incident_logits, prepare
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
            "user_cpu": [5] * 10 + [50] * 10,  # constant before the start: ignored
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
