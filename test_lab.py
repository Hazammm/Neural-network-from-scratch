import pytest

from lab import HEALTHY, STEPS, Run

SEEDS = [1, 2, 3, 4, 5]


def finished(seed=1, **settings):
    run = Run(**settings, seed=seed)
    for _ in range(STEPS):
        run.step()
    return run


@pytest.mark.parametrize("seed", SEEDS)
def test_the_healthy_network_learns_points_it_never_saw(seed):
    assert finished(seed, **HEALTHY).accuracy() >= 0.95


def test_a_straight_line_cannot_solve_the_spirals():
    no_hidden_layers = HEALTHY | {"depth": 0, "learning_rate": 1}
    assert finished(**no_hidden_layers).accuracy() < 0.8
