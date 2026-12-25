"""One training run on two spirals."""

import numpy as np

from network import Network, loss

WIDTH = 8  # neurons in each hidden layer
STEPS = 1000  # length of a run

# A network that works.
HEALTHY = {"activation": "relu", "depth": 8, "learning_rate": 0.05, "weight_scale": 1}


def spirals(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Points on two interleaved spirals. No straight line can separate them."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    t = np.sqrt(rng.random(n))  # the square root spreads points evenly along the arm
    angle = 2 * np.pi * t + np.pi * y
    X = np.column_stack([t * np.cos(angle), t * np.sin(angle)])
    return X + rng.normal(scale=0.03, size=X.shape), y[:, None]


X, Y = spirals(200, seed=1)
X_UNSEEN, Y_UNSEEN = spirals(200, seed=2)


class Run:
    def __init__(
        self,
        activation: str,
        depth: int,
        learning_rate: float,
        weight_scale: float,
        seed: int = 1,
    ):
        sizes = [2] + [WIDTH] * depth + [1]
        self.net = Network(sizes, activation, weight_scale, seed)
        self.learning_rate = learning_rate
        self.losses = []

    def step(self) -> None:
        self.losses.append(loss(self.net.forward(X), Y))
        self.net.backward(Y)
        self.net.step(self.learning_rate)

    def accuracy(self) -> float:
        """Share it gets right among points it was never trained on."""
        return float(np.mean((self.net.forward(X_UNSEEN) > 0) == Y_UNSEEN))
