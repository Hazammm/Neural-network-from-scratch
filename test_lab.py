from itertools import pairwise

import numpy as np
import pytest

from experiments import SEEDS, train
from lab import BREAKS, HEALTHY, STEPS, Run


@pytest.mark.parametrize("seed", SEEDS)
def test_the_healthy_network_learns_points_it_never_saw(seed):
    run = train(**HEALTHY, seed=seed)
    assert run.accuracy() >= 0.95
    assert run.verdict() == "It works"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(
    "name, title",
    [
        ("Sigmoid neurons", "The gradient vanished"),
        ("Huge starting weights", "The gradient exploded"),
        ("All-zero weights", "Nothing moves"),
        ("Learning rate too high", "The neurons died"),
        ("Learning rate too low", "Too slow"),
    ],
)
def test_each_break_fails_for_the_stated_reason(seed, name, title):
    run = train(**HEALTHY | BREAKS[name], seed=seed)
    assert run.accuracy() < 0.95
    assert run.verdict() == title


def test_a_straight_line_cannot_solve_the_spirals():
    no_hidden_layers = HEALTHY | {"depth": 0, "learning_rate": 1}
    assert train(**no_hidden_layers).accuracy() < 0.8


def test_a_dead_layer_blocks_every_layer_before_it():
    run = train(**HEALTHY | BREAKS["Learning rate too high"])
    dead = next(i for i, layer in enumerate(run.stuck()) if layer.all())
    assert all(not layer.any() for layer in run.gradients()[: dead + 1])


def test_a_run_that_has_only_just_started_is_not_called_a_failure():
    run = Run(**HEALTHY)
    run.step()
    assert run.verdict() == "Training"


@pytest.mark.parametrize("change", [{}, *BREAKS.values()])
def test_the_explanation_fills_in_every_number(change):
    run = train(**HEALTHY | change)
    assert not any(gap in run.explain() for gap in ("{", "None", "nan", "inf"))


def test_a_loss_that_overflows_reports_the_largest_number_it_reached():
    run = Run(**HEALTHY)
    run.step()
    run.losses += [1e50, np.inf]
    assert "a number with 51 digits" in run.explain()


def test_an_explosion_with_a_small_loss_is_not_exaggerated():
    run = train("relu", depth=8, weight_scale=2, learning_rate=0.5)
    assert run.verdict() == "The gradient exploded"
    assert "The loss reached 2.41," in run.explain()


def test_the_verdict_does_not_flicker_while_a_network_thrashes():
    run = Run("tanh", depth=4, learning_rate=5, weight_scale=1)
    verdicts = []
    for _ in range(STEPS):
        run.step()
        verdicts.append(run.verdict())
    changes = sum(a != b for a, b in pairwise(verdicts))
    assert changes == 1, f"the headline changed {changes} times"
