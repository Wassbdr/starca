"""Splitting whole fault runs must keep overlapping windows on one side."""

import pytest
import torch
from torch_geometric.data import Data

from rca_pipeline.common import split_by_run, stratified_split_shuffle
from rca_pipeline.graph_builder import GraphBuilder

NAMES = {"orders": 0, "carts": 1}


@pytest.fixture
def windows():
    """Six runs of 20 samples, a minute apart, three per root cause."""
    snapshots = []
    for run in range(6):
        for step in range(20):
            snapshots.append(
                Data(
                    x=torch.full((2, 1), float(100 * run + step)),
                    time_step=run * 100.0 + step * 2.0,
                    y=torch.tensor([1]),
                    root_cause=["orders" if run % 2 else "carts"],
                )
            )
    builder = GraphBuilder.__new__(GraphBuilder)
    builder.edge_index = torch.zeros((2, 0), dtype=torch.long)
    return builder.create_sliding_windows(snapshots, 12)


def samples(data):
    return {value for d in data for value in d.x.flatten().tolist()}


@pytest.mark.parametrize("seed", [7, 42, 123])
def test_no_run_and_no_sample_is_on_both_sides(windows, seed):
    train, test = split_by_run(windows, name_to_idx=NAMES, seed=seed)
    assert len(train) + len(test) == len(windows) == 6 * 9
    assert not {d.run for d in train} & {d.run for d in test}
    assert not samples(train) & samples(test)
    assert {d.root_cause[0] for d in test} == {"orders", "carts"}


def test_the_split_by_window_does_share_samples(windows):
    """The reason split_by_run exists."""
    train, test = stratified_split_shuffle(windows, name_to_idx=NAMES, seed=42)
    assert samples(train) & samples(test)


def test_a_single_run_of_a_cause_stays_in_training(windows, caplog):
    kept = [d for d in windows if d.run != 1 and d.run != 3]  # one run of orders left
    train, test = split_by_run(kept, name_to_idx=NAMES)
    assert {d.root_cause[0] for d in test} == {"carts"}
    assert "'orders' has a single run" in caplog.text


def test_it_refuses_what_it_cannot_split(windows):
    with pytest.raises(ValueError, match="at least two runs"):
        split_by_run([d for d in windows if d.run == 0], name_to_idx=NAMES)
    with pytest.raises(ValueError, match="needs a `run`"):
        split_by_run([Data(x=torch.zeros(2, 1, 12), root_cause=["carts"])])
