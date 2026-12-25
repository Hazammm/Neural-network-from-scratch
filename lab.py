"""One training run on two spirals, and a plain reading of what its gradients say."""

import numpy as np

from network import Network, loss, sigmoid

WIDTH = 8  # neurons in each hidden layer
STEPS = 1000  # length of a run

# A network that works, and five ways to break it by changing one setting.
HEALTHY = {"activation": "relu", "depth": 8, "learning_rate": 0.05, "weight_scale": 1}
BREAKS = {
    "Sigmoid neurons": {"activation": "sigmoid"},
    "Huge starting weights": {"weight_scale": 3},
    "All-zero weights": {"weight_scale": 0},
    "Learning rate too high": {"learning_rate": 2},
    "Learning rate too low": {"learning_rate": 0.001},
}

VERDICTS = {
    "Training": "It corrects itself after every look at the points. Watch the yellow "
    "region wrap itself around the spiral.",
    "It works": "It gets {accuracy:g}% right on points it has never seen. The gradient "
    "reaches every layer, so they all learn together.",
    "Nothing moves": "With every weight at zero, all the neurons give the same answer "
    "and the gradient is exactly 0. There is nothing to learn from. Fix: start from "
    "small random weights.",
    "The gradient exploded": "Oversized weights multiply the signal at every layer. The "
    "loss reached {peak}, and the correction that followed "
    "wrecked the network. Fix: smaller starting weights, and a lower learning rate if "
    "that is not enough.",
    "The neurons died": "All {width} neurons in layer {layer} now output zero for every "
    "point. A ReLU has no slope there, so no gradient gets past the layer and it can "
    "never recover. Fix: a lower learning rate.",
    "The neurons jammed": "All {width} neurons in layer {layer} are pinned to the flat "
    "ends of their curve. With almost no slope there, almost no gradient gets past. "
    "Fix: a lower learning rate.",
    "The gradient vanished": "By the time it reaches layer 1 it has faded to {faded}. "
    "Every layer shrinks it, and sigmoid neurons and tiny weights shrink it most. Fix: "
    "ReLU or tanh neurons, or bigger starting weights.",
    "The steps are too big": "The loss keeps jumping back up instead of settling. Each "
    "step leaps over the answer and lands somewhere worse. Fix: a lower learning rate, "
    "or different starting weights.",
    "Too slow": "After {steps:,} steps it still gets only {accuracy:g}% right. Each step "
    "is too small to get there in time. Fix: a higher learning rate.",
}

np.seterr(over="ignore", invalid="ignore")  # networks blowing up is the point here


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

# The square the page draws, row by row from the top left.
EDGE, PIXELS = 1.2, 40
ticks = np.linspace(-EDGE, EDGE, PIXELS)
PICTURE = np.stack(np.meshgrid(ticks, -ticks), axis=-1).reshape(-1, 2)


def typical(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Root mean square: the usual size of some numbers, whatever their signs."""
    return np.sqrt(np.mean(values**2, axis=axis))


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
        self.activation = activation
        self.learning_rate = learning_rate
        self.losses = []

    def step(self) -> None:
        self.losses.append(loss(self.net.forward(X), Y))
        self.net.backward(Y)
        if len(self.losses) == 1:
            self.first_gradients = self.gradients()
        self.net.step(self.learning_rate)

    def gradients(self) -> list[np.ndarray]:
        """How hard the last step pushed on each neuron's weights, layer by layer."""
        return [typical(dW, axis=0) for dW in self.net.dW]

    def stuck(self) -> list[np.ndarray]:
        """Neurons that are flat for every point: no slope, so no gradient gets past."""
        self.net.forward(X)
        return [self.net.slope(a).max(axis=0) < 0.01 for a in self.net.a[1:]]

    def accuracy(self) -> float:
        """Share it gets right among points it was never trained on."""
        return float(np.mean((self.net.forward(X_UNSEEN) > 0) == Y_UNSEEN))

    def verdict(self) -> str:
        """Name what went wrong, if anything. The limits come from 5,292 trial runs."""
        first = [typical(layer) for layer in self.first_gradients]
        finished = len(self.losses) >= STEPS
        # A dead ReLU layer can never recover. A jammed layer can, so judge it at the end.
        layer_is_flat = (finished or self.activation == "relu") and any(
            layer.all() for layer in self.stuck()
        )

        if not any(first):
            return "Nothing moves"
        if not np.isfinite(self.losses[-1]) or (layer_is_flat and max(first) > 1):
            return "The gradient exploded"
        if layer_is_flat:
            return f"The neurons {'died' if self.activation == 'relu' else 'jammed'}"
        if first[0] < 1e-5:
            return "The gradient vanished"
        if not finished:
            return "Training"
        if self.accuracy() >= 0.95:
            return "It works"
        still_jumping = np.mean(np.diff(self.losses[-200:]) > 0) > 0.1
        return "The steps are too big" if still_jumping else "Too slow"

    def explain(self) -> str:
        flat = [i for i, layer in enumerate(self.stuck(), start=1) if layer.all()]
        first = typical(self.first_gradients[0])
        losses = np.array(self.losses)
        peak = losses[np.isfinite(losses)].max()
        digits = len(f"{peak:.0f}")
        return VERDICTS[self.verdict()].format(
            accuracy=self.accuracy() * 100,
            peak=f"a number with {digits} digits" if digits > 3 else f"{peak:.3g}",
            faded=np.format_float_positional(first, precision=1, fractional=False),
            layer=flat[0] if flat else None,
            steps=STEPS,
            width=WIDTH,
        )

    def snapshot(self) -> dict:
        """Everything the page draws."""
        return {
            "step": len(self.losses),
            "losses": np.array(self.losses),
            "gradients": self.gradients(),
            "stuck": [layer.tolist() for layer in self.stuck()],
            "belief": sigmoid(self.net.forward(PICTURE))[:, 0],
            "accuracy": self.accuracy(),
            "title": self.verdict(),
            "detail": self.explain(),
        }
