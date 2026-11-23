import numpy as np

from mtp_rl.baselines import nn_lengths, random_lengths
from mtp_rl.data import Cluster


def line_cluster(n=6):
    x = np.arange(n, dtype=float)
    return Cluster("t", 0, np.arange(n), np.stack([x, 0 * x], 1), np.abs(x[:, None] - x[None]))


def test_nn_on_line_from_end_is_optimal():
    c = line_cluster()
    l = nn_lengths(c)
    assert l.min() == 2 * 5          # optimal closed tour on a line
    assert len(l) == c.size


def test_random_is_valid_and_not_better_than_optimal():
    c = line_cluster()
    l = random_lengths(c, samples=50)
    assert (l >= 10).all() and len(l) == 50
