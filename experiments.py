"""Train every setting on the map five times and save what happened to results.json.

That is 10,080 training runs: under an hour on a 2-core laptop.
"""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from lab import BREAKS, HEALTHY, STEPS, WIDTH, Run

ACTIVATIONS = ["relu", "tanh", "sigmoid"]
DEPTHS = [2, 4, 8]
SCALES = [0, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10]
RATES = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
SEEDS = [1, 2, 3, 4, 5]


def train(activation, depth, weight_scale, learning_rate, seed=1) -> Run:
    run = Run(activation, depth, learning_rate, weight_scale, seed)
    for _ in range(STEPS):
        run.step()
    return run


def outcome(setting: tuple) -> tuple[float, str]:
    run = train(*setting)
    return run.accuracy(), run.verdict()


def main() -> None:
    grid = ACTIVATIONS, DEPTHS, SCALES, RATES, SEEDS
    with ProcessPoolExecutor() as pool:
        outcomes = list(pool.map(outcome, product(*grid), chunksize=20))
    shape = [len(axis) for axis in grid]
    accuracy = np.reshape([a for a, _ in outcomes], shape).mean(axis=-1)
    verdicts = np.reshape([v for _, v in outcomes], shape)

    def per_network(summary) -> dict:
        return {
            name: {depth: summary(a, d) for d, depth in enumerate(DEPTHS)}
            for a, name in enumerate(ACTIVATIONS)
        }

    results = {
        "steps": STEPS,
        "width": WIDTH,
        "scales": SCALES,
        "rates": RATES,
        "healthy": HEALTHY,
        "breaks": BREAKS,
        "healthy_losses": [float(f"{x:.3g}") for x in train(**HEALTHY).losses],
        # accuracy[activation][depth][scale][rate], averaged over the five seeds
        "accuracy": per_network(lambda a, d: accuracy[a, d].round(3).tolist()),
        # the share of settings on each map that average at least 95%
        "works": per_network(lambda a, d: float(np.mean(accuracy[a, d] >= 0.95))),
        "verdicts": per_network(lambda a, d: Counter(verdicts[a, d].ravel().tolist())),
    }
    Path("results.json").write_text(json.dumps(results), encoding="utf-8")
    print(json.dumps({key: results[key] for key in ("works", "verdicts")}, indent=2))


if __name__ == "__main__":
    main()
