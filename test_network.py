import numpy as np
import pytest

from network import Network, loss

ACTIVATIONS = ["sigmoid", "tanh", "relu"]


@pytest.fixture
def points():
    rng = np.random.default_rng(3)
    return rng.normal(size=(20, 2)), rng.integers(0, 2, size=(20, 1)).astype(float)


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_backward_matches_the_measured_gradient(points, activation):
    """A gradient by definition: nudge one weight and see how far the loss moves."""
    X, y = points
    net = Network([2, 5, 4, 1], activation, seed=4)
    net.forward(X)
    net.backward(y)

    nudge = 1e-5
    for weights, gradient in zip(net.W + net.b, net.dW + net.db):
        for i in np.ndindex(weights.shape):
            original = weights[i]
            weights[i] = original + nudge
            up = loss(net.forward(X), y)
            weights[i] = original - nudge
            down = loss(net.forward(X), y)
            weights[i] = original
            assert gradient[i] == pytest.approx((up - down) / (2 * nudge), abs=1e-8)


def test_loss_stays_finite_when_a_score_is_huge():
    assert loss(np.array([[1000.0]]), np.array([[1.0]])) == 0
    assert loss(np.array([[1000.0]]), np.array([[0.0]])) == 1000
