"""A fully connected neural network, written from scratch with NumPy.

It answers a yes/no question about each point.
Every array has one row per point and one column per neuron.
"""

from itertools import pairwise

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# name: (function, its slope in terms of its own output, gain for starting weights)
ACTIVATIONS = {
    "sigmoid": (sigmoid, lambda a: a * (1 - a), 1),
    "tanh": (np.tanh, lambda a: 1 - a * a, 1),
    "relu": (lambda z: np.maximum(z, 0), lambda a: a > 0, 2),
}


class Network:
    def __init__(
        self, sizes: list[int], activation: str, weight_scale: float = 1, seed: int = 0
    ):
        """weight_scale multiplies the textbook starting weights (He or Xavier)."""
        rng = np.random.default_rng(seed)
        self.f, self.slope, gain = ACTIVATIONS[activation]
        self.W = [
            rng.normal(size=(n_in, n_out)) * np.sqrt(gain / n_in) * weight_scale
            for n_in, n_out in pairwise(sizes)
        ]
        self.b = [np.zeros(n_out) for n_out in sizes[1:]]

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Layer by layer: z = a·W + b, then a = f(z).

        The last layer's z is returned as the score: above 0 means yes.
        """
        self.a = [X]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            self.a.append(self.f(self.a[-1] @ W + b))
        self.scores = self.a[-1] @ self.W[-1] + self.b[-1]
        return self.scores

    def backward(self, y: np.ndarray) -> None:
        """The chain rule, from the last layer back to the first."""
        self.dW = [None] * len(self.W)
        self.db = [None] * len(self.b)
        delta = (sigmoid(self.scores) - y) / len(y)  # dLoss/dz
        for layer in reversed(range(len(self.W))):
            self.dW[layer] = self.a[layer].T @ delta
            self.db[layer] = delta.sum(axis=0)
            delta = delta @ self.W[layer].T * self.slope(self.a[layer])

    def step(self, learning_rate: float) -> None:
        """Plain gradient descent. Adam or clipping would hide the failures on show."""
        for weights, gradient in zip(self.W + self.b, self.dW + self.db):
            weights -= learning_rate * gradient


def loss(scores: np.ndarray, y: np.ndarray) -> float:
    """Cross-entropy straight from the scores, so a huge score never becomes log(0)."""
    return float(np.mean(np.logaddexp(0, scores) - scores * y))
