"""The rules of Stage 1, checked on a freshly generated set."""
from collections import Counter
from itertools import product

import numpy as np
import pytest

from atomarrays import dataset
from atomarrays.envdist import Environments, env_distance
from atomarrays.families import CONNECTED_CLASSES, FAMILIES, SIZES
from atomarrays.geometry import MAX_GAP, distances, is_connected

SEED = 2026


@pytest.fixture(scope="module")
def pool():
    return dataset.generate_pool(SEED)


@pytest.fixture(scope="module")
def kept(pool):
    return dataset.select(pool, SEED)


def pos(r):
    return np.array(r["positions"])


def nn(r):
    return (distances(pos(r)) + 99 * np.eye(r["n"])).min(1)


def test_pool_size_and_reproducible(pool):
    assert Counter(r["family"] for r in pool) == {f: 120 for f in FAMILIES}
    assert dataset.generate_pool(SEED) == pool


def test_buildable(pool):
    dataset.check_with_pulser(pool)
    for r in pool:
        assert r["n"] in SIZES
        if r["class"] in CONNECTED_CLASSES:
            assert is_connected(pos(r), MAX_GAP)


def test_parameter_ranges(pool):
    for r in pool:
        p, f = r["params"], r["family"]
        if r["class"] in ("lines", "regular"):
            assert 0.70 <= p["spacing"] <= 0.98
            assert nn(r).min() >= 0.70 - 1e-6 and nn(r).max() <= 0.98 + 1e-6
        if r["class"] == "sparse":
            assert nn(r).min() >= 1.0 and nn(r).max() <= 1.45 + 1e-6
            assert len(r["edges"]) == 0
        if f == "random_filling":
            assert 0.5 <= p["filling"] <= 0.75
        if f == "displaced_lattice":
            assert 0.04 <= p["displacement"] <= 0.12


def test_clusters_strong_inside_weak_between(pool):
    for r in pool:
        if r["class"] != "clustered":
            continue
        p = r["params"]
        label = np.repeat(np.arange(len(p["groups"])), p["groups"])
        other = label[:, None] != label[None]
        d = distances(pos(r))
        assert np.isclose(d[other].min(), p["gap"], atol=1e-6)
        assert np.allclose(nn(r), p["spacing"], atol=1e-6)


def test_displaced_atoms_move_by_delta(pool):
    by_id = {r["id"]: r for r in pool}
    for r in pool:
        if r["parent"]:
            shift = pos(r) - pos(by_id[r["parent"]])
            # Recentring adds one common vector, no longer than delta.
            assert np.linalg.norm(shift, axis=1).max() <= 2 * r["params"]["displacement"] + 1e-6


def test_counts(kept):
    assert len({r["id"] for r in kept}) == 400
    assert Counter(r["class"] for r in kept) == dataset.CLASS_TOTALS
    assert set(Counter((r["split"], r["role"]) for r in kept).values()) == {100}
    assert all(r["n"] in dataset.ROLE_SIZES[r["role"]] for r in kept)


def test_no_leakage(kept):
    split = {r["id"]: r["split"] for r in kept}
    roots = {}
    for r in kept:
        roots.setdefault(r["parent"] or r["id"], set()).add(split[r["id"]])
    assert all(len(s) == 1 for s in roots.values())
    env = {r["id"]: Environments(pos(r)) for r in kept}
    a, b = ([env[i] for i in split if split[i] == s] for s in dataset.SPLITS)
    near = [(x, y) for x, y in product(a, b) if abs(x.profile - y.profile).sum() < dataset.LEAK_D0]
    assert near and min(env_distance(x, y) for x, y in near) >= dataset.LEAK_D0


def brute_force_distance(p, q):
    """D_0 for two 6-atom arrays, straight from the formula (no ties, no merging)."""
    from itertools import permutations

    from scipy.optimize import linear_sum_assignment

    from atomarrays.geometry import interaction
    A, B = interaction(p), interaction(q)
    cost = np.empty((6, 6))
    for i, j in product(range(6), range(6)):
        a = [i] + [k for k in range(6) if k != i]
        rest, best = [k for k in range(6) if k != j], np.inf
        for s in permutations(rest):
            X, Y = A[np.ix_(a, a)], B[np.ix_((j,) + s, (j,) + s)]
            c = sum(max(X[0, k], X[0, l], Y[0, k], Y[0, l]) * abs(X[k, l] - Y[k, l])
                    for l in range(6) for k in range(l))
            best = min(best, c)
        cost[i, j] = best
    return cost[linear_sum_assignment(cost)].mean()


def test_env_distance(pool):
    small = [r for r in pool if r["n"] == 6]
    rng = np.random.default_rng(0)
    for _ in range(5):
        x, y = rng.choice(len(small), 2, replace=False)
        p, q = pos(small[x]), pos(small[y])
        ex, ey = Environments(p), Environments(q)
        d = env_distance(ex, ey)
        assert d == pytest.approx(brute_force_distance(p, q), abs=1e-5)
        assert abs(ex.profile - ey.profile).sum() <= d + 1e-5     # the pre-filter is a lower bound
    big = pos(next(r for r in pool if r["family"] == "triangular" and r["n"] == 14))
    t = np.array([[0.6, -0.8], [0.8, 0.6]])
    assert env_distance(Environments(big), Environments(big[::-1] @ t)) < 1e-5
