"""The page and the README quote results.json, so check it against the code and their claims."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import DEPTHS, RATES, SCALES, SEEDS, train
from lab import BREAKS, HEALTHY

RESULTS = json.loads(Path(__file__).with_name("results.json").read_text())


def stored(activation, depth, learning_rate, weight_scale):
    row = SCALES.index(weight_scale), RATES.index(learning_rate)
    return np.array(RESULTS["accuracy"][activation][str(depth)])[row]


@pytest.mark.parametrize("change", [{}, *BREAKS.values()])
def test_the_saved_map_matches_fresh_runs(change):
    setting = HEALTHY | change
    fresh = np.mean([train(**setting, seed=seed).accuracy() for seed in SEEDS])
    assert stored(**setting) == pytest.approx(fresh, abs=0.01)


def test_deeper_networks_have_a_smaller_safe_zone():
    for works in RESULTS["works"].values():
        two, four, eight = (works[str(depth)] for depth in DEPTHS)
        assert two > four > eight


def test_the_opening_network_is_the_only_reliable_one_on_its_map():
    accuracy = np.array(RESULTS["accuracy"]["relu"]["8"])
    assert accuracy.size == 224
    assert np.sum(accuracy >= 0.95) == 1
    assert stored(**HEALTHY) >= 0.95
