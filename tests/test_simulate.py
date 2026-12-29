"""The solver against an independent integrator, exact cases and finite differences."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from atomarrays.dataset import load
from atomarrays.simulate import Simulator, random_pulse, violation_weight

ARRAYS = load("data/arrays.jsonl")


def reference_score(pos, theta, T):
    """Dense Hamiltonian, adaptive Runge-Kutta, no code shared with the solver."""
    n = len(pos)
    X, N = np.array([[0, 1], [1, 0]]), np.diag([0, 1])

    def site(op, i):
        return np.kron(np.kron(np.eye(2**i), op), np.eye(2 ** (n - 1 - i)))
    ns = [site(N, i) for i in range(n)]
    sx, sn = sum(site(X, i) for i in range(n)), sum(ns)
    V, obs = np.zeros_like(sn, float), sn.astype(float)
    for i in range(n):
        for j in range(i):
            r = np.linalg.norm(pos[i] - pos[j])
            V += ns[i] @ ns[j] / r**6
            obs -= violation_weight(r) * ns[i] @ ns[j]

    def rhs(t, y):
        om = np.interp(t / T, np.linspace(0, 1, 6), [0, *theta[:4], 0])
        de = np.interp(t / T, np.linspace(0, 1, 5), theta[4:])
        return -1j * (om / 2 * (sx @ y) + (np.diag(V) - de * np.diag(sn)) * y)
    y0 = np.zeros(2**n, complex)
    y0[0] = 1
    y = solve_ivp(rhs, (0, T), y0, method="DOP853", rtol=1e-9, atol=1e-11).y[:, -1]
    return float((abs(y) ** 2 * np.diag(obs)).sum() / n)


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_against_independent_integrator(turns):
    rng = np.random.default_rng(turns)
    small = [r for r in ARRAYS if r["n"] == 6]
    for r in rng.choice(len(small), 6, replace=False):
        pos, theta = np.array(small[r]["positions"]), random_pulse(rng)
        assert abs(Simulator(pos, turns * np.pi).score(theta) - reference_score(pos, theta, turns * np.pi)) < 2e-3


def test_gradient():
    rng = np.random.default_rng(0)
    sim, theta = Simulator(ARRAYS[45]["positions"], 2 * np.pi), random_pulse(rng)
    f, g = sim.score_and_gradient(theta)
    assert f == pytest.approx(sim.score(theta), abs=1e-12)
    for k, e in enumerate(1e-5 * np.eye(9)):
        assert g[k] == pytest.approx((sim.score(theta + e) - sim.score(theta - e)) / 2e-5, abs=1e-7)


def test_isolated_atoms():
    # Far-apart atoms on resonance: P = sin^2(area / 2).
    sim = Simulator(np.c_[100.0 * np.arange(3), np.zeros(3)], np.pi)
    theta = np.r_[np.full(4, 0.7), np.zeros(5)]
    area = 0.7 * np.pi * 0.8              # trapezoid, ramps over 1/5 at both ends
    assert sim.score(theta) == pytest.approx(np.sin(area / 2) ** 2, abs=1e-3)
