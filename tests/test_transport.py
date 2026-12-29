"""Stage 2: the statements of Section 4 that must hold for every pair."""
from itertools import permutations

import numpy as np
import pytest

from atomarrays.dataset import load
from atomarrays.envdist import env_costs
from atomarrays.transport import ALPHAS, SIGNALS, Array, compare

RECORDS = load("data/arrays.jsonl")


@pytest.fixture(scope="module")
def pairs():
    rng = np.random.default_rng(3)
    out = []
    for i, j in rng.integers(len(RECORDS), size=(12, 2)):
        a, b = Array(RECORDS[i]["positions"]), Array(RECORDS[j]["positions"])
        out.append((a, b, compare(a, b)))
    return out


@pytest.mark.parametrize("weight", ["max", "one", "centre"])
def test_env_costs_match_brute_force(weight):
    rng = np.random.default_rng(1)
    k = rng.random((6, 5, 5))
    k = (k + k.transpose(0, 2, 1)) / 2
    k[:, range(5), range(5)] = 1

    def brute(a, b):
        best = np.inf
        for s in permutations(range(1, 5)):
            c = b[np.ix_((0,) + s, (0,) + s)]
            w = np.maximum(np.maximum.outer(a[0], a[0]), np.maximum.outer(c[0], c[0]))
            if weight == "one":
                w = np.ones_like(w)
            if weight == "centre":
                w = np.zeros_like(w)
                w[0] = w[:, 0] = 1
            best = min(best, (w * abs(a - c))[np.triu_indices(5, 1)].sum())
        return best
    assert env_costs(k[:3], k[3:], weight) == pytest.approx(np.array([[brute(a, b) for b in k[3:]] for a in k[:3]]))


def test_bounds(pairs):
    for a, b, d in pairs:
        assert set(d) == set(SIGNALS) and all(np.isfinite(v) and v >= -1e-9 for v in d.values())
        # Proposition "simple descriptors see only part": W1 of the degree inside the environment.
        x, y = (e.env[6].k[:, 0, 1:].sum(1) for e in (a, b))
        assert abs(a.env[6].mass @ x - b.env[6].mass @ y) <= d["D0"] + 1e-6
        assert d["mean_degree"] <= d["w1_degree"] + 1e-9 and d["nn_distance"] <= d["w1_nn_distance"] + 1e-9
        # Smaller weights cannot increase the cost.
        assert d["D0_weight_centre"] <= d["D0"] + 1e-6 <= d["D0_weight_one"] + 2e-6
        # Proposition "global structure adds nothing": D_alpha >= (1 - alpha) D_0.
        for alpha in ALPHAS:
            assert d[f"FGW_{alpha}"] >= (1 - alpha) * d["D0"] - 1e-6
        # The product coupling bounds GW.
        product = (a.K**2).mean() + (b.K**2).mean() - 2 * a.K.mean() * b.K.mean()
        assert d["GW"] <= product + 1e-9


def test_zero_for_a_rotated_copy():
    r = next(r for r in RECORDS if r["family"] == "kagome" and r["n"] == 12)
    pos, t = np.array(r["positions"]), np.array([[0.6, -0.8], [0.8, 0.6]])
    d = compare(Array(pos), Array(pos[::-1] @ t))
    assert max(v for k, v in d.items() if k != "GW") < 1e-4 and d["GW"] < 1e-4
