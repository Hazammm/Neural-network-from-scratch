import numpy as np

from network import loss


def test_loss_stays_finite_when_a_score_is_huge():
    assert loss(np.array([[1000.0]]), np.array([[1.0]])) == 0
    assert loss(np.array([[1000.0]]), np.array([[0.0]])) == 1000
