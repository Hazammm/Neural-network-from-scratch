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


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_training_matches_pytorch(points, activation):
    """Same starting weights and data: the loss must agree at each of 100 steps."""
    torch = pytest.importorskip("torch")
    nn = torch.nn
    X, y = points
    mine = Network([2, 8, 8, 1], activation, seed=1)

    f = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU}[activation]
    theirs = nn.Sequential(
        nn.Linear(2, 8), f(), nn.Linear(8, 8), f(), nn.Linear(8, 1)
    ).double()
    with torch.no_grad():
        for layer, W, b in zip(theirs[::2], mine.W, mine.b):
            layer.weight.copy_(torch.from_numpy(W.T))
            layer.bias.copy_(torch.from_numpy(b))
    optimizer = torch.optim.SGD(theirs.parameters(), lr=0.5)

    for _ in range(100):
        their_loss = nn.functional.binary_cross_entropy_with_logits(
            theirs(torch.from_numpy(X)), torch.from_numpy(y)
        )
        optimizer.zero_grad()
        their_loss.backward()
        optimizer.step()

        my_loss = loss(mine.forward(X), y)
        mine.backward(y)
        mine.step(0.5)
        assert my_loss == pytest.approx(their_loss.item(), abs=1e-12)


def test_loss_stays_finite_when_a_score_is_huge():
    assert loss(np.array([[1000.0]]), np.array([[1.0]])) == 0
    assert loss(np.array([[1000.0]]), np.array([[0.0]])) == 1000
