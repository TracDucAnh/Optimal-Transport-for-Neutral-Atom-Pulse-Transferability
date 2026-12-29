import numpy as np

from atomarrays import fresh
from atomarrays.transport import Array, compare
from scripts.run_fresh import CUT, SOURCES, second_try


def test_quota_is_200():
    assert sum(fresh.quotas().values()) == 200


def test_signals_match_stage2():
    a, b = (Array(r["positions"]) for r in (SOURCES[3], SOURCES[150]))
    full = compare(a, b, seed=[1, 2])
    assert np.allclose(fresh.signals(a, b, [1, 2]), [full[s] for s in fresh.SIGNALS], rtol=1e-12)


def test_random_tries_match_a_simulated_lottery():
    rng = np.random.default_rng(0)
    first = rng.random((2, 200)); two = first * rng.random((2, 200)); far = rng.random((2, 200)) > .7
    _, chance, _ = second_try(first, two, far)
    draws = [np.where([rng.permutation(f) for f in far], two, first).mean() for _ in range(4000)]
    assert abs(np.mean(draws) - chance) < 1e-3
    assert CUT == 1.0
