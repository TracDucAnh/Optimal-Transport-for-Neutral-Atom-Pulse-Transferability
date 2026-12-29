import numpy as np

from atomarrays.stream import run


def test_run_by_hand():
    d = np.abs(np.subtract.outer([0., 1., 5., 5.5], [0., 1., 5., 5.5]))
    loss = np.arange(16.).reshape(4, 4) + 1                  # loss[target, source]
    got, stored = run(np.array([[0, 1, 2, 3], [3, 2, 0, 1]]), d, loss, np.zeros(4), lambda t, near, lost: near > 2)
    assert stored.tolist() == [[True, False, True, False], [True, False, True, False]]
    assert got.tolist() == [[0, loss[1, 0], 0, loss[3, 2]], [0, loss[2, 3], 0, loss[1, 0]]]


def test_never_uses_the_future():
    rng = np.random.default_rng(0)
    d, loss = rng.random((9, 9)), rng.random((9, 9))
    s = np.array([rng.permutation(9) for _ in range(20)])
    a, _ = run(s, d, loss, np.zeros(9), lambda t, near, lost: near > .3)
    b, _ = run(s[:, :5], d, loss, np.zeros(9), lambda t, near, lost: near > .3)
    assert np.array_equal(a[:, :5], b)
