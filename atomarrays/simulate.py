"""Pulse, score F_A(theta) with exact gradient, and the optimiser (proposal, Section 3)."""
import ctypes

import numpy as np
from scipy.optimize import minimize

from . import native
from .geometry import distances

K_MAX = 150                       # evaluations (score + gradient) per run
STEPS_PER_PI = 48                 # Strang steps per Omega_max T = pi
DELTA_MAX = 4.0                   # detuning range, in units of Omega_max
G_RANGE = (0.83, 1.20)            # violation weight falls from 1 to 0
# theta = 4 interior knots of Omega (zero at both ends) + 5 knots of Delta, piecewise linear
BOUNDS = [(0.0, 1.0)] * 4 + [(-DELTA_MAX, DELTA_MAX)] * 5


def _library():
    f = native.load("evolve.c").evolve
    f.restype = ctypes.c_double
    p = ctypes.c_void_p
    f.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double] + [p] * 11
    return f


_evolve = _library()


def knots_to_steps(steps):
    """Matrices giving Omega and Delta at the step midpoints from theta."""
    t = (np.arange(steps) + 0.5) / steps
    omega = np.array([np.interp(t, np.linspace(0, 1, 6), row) for row in np.eye(6)[1:5]]).T
    delta = np.array([np.interp(t, np.linspace(0, 1, 5), row) for row in np.eye(5)]).T
    return omega, delta


def violation_weight(r):
    x = np.clip((G_RANGE[1] - r) / (G_RANGE[1] - G_RANGE[0]), 0, 1)
    return x * x * (3 - 2 * x)


class Scored:
    """Anything with score and score_and_gradient can be optimised."""

    def optimise(self, theta0):
        """Best pulse found, and the score at every evaluation (the first is theta0)."""
        trace, best = [], [-np.inf, None]

        def loss(theta):
            f, g = self.score_and_gradient(theta)
            trace.append(f)
            if f > best[0]:
                best[:] = [f, theta.copy()]
            if len(trace) >= K_MAX:
                raise StopIteration
            return -f, -g
        try:
            minimize(loss, theta0, jac=True, method="L-BFGS-B", bounds=BOUNDS,
                     options={"ftol": 1e-7, "gtol": 1e-6, "maxfun": K_MAX})
        except StopIteration:
            pass
        return best[1], best[0], np.array(trace)


class Simulator(Scored):
    """Score of pulses on one array, for one duration T (units 1/Omega_max).

    centre: score only f_i of this atom instead of the average over atoms.
    detuning: a constant shift per atom, e.g. from its thermal motion.
    """

    def __init__(self, positions, T, steps=None, centre=None, detuning=None):
        pos = np.asarray(positions, float)
        self.n, self.T = len(pos), T
        self.steps = steps or int(np.ceil(STEPS_PER_PI * T / np.pi))
        self.dt = T / self.steps
        self.to_omega, self.to_delta = knots_to_steps(self.steps)
        bits = (np.arange(2**self.n)[:, None] >> np.arange(self.n)) & 1
        r = distances(pos) + 1e9 * np.eye(self.n)
        energy = ((bits @ r**-6.0) * bits).sum(1) / 2
        self.pop = bits.sum(1).astype(np.int32)
        if detuning is not None:
            energy = energy - bits @ detuning
        if centre is None:
            self.obs = (self.pop - ((bits @ violation_weight(r)) * bits).sum(1) / 2) / self.n
        else:
            self.obs = bits[:, centre] * (1 - bits @ violation_weight(r)[centre] / 2)
        a = energy * self.dt
        self.phases = [np.cos(a / 2), -np.sin(a / 2), np.cos(a), -np.sin(a)]
        self.work = np.empty(4 * 2**self.n)
        self.g = np.empty((2, self.steps))

    def _call(self, theta, grad):
        omega, delta = self.to_omega @ theta[:4], self.to_delta @ theta[4:]
        ptr = [x.ctypes.data for x in (omega, delta, *self.phases, self.pop, self.obs, self.work)]
        return _evolve(self.n, self.steps, self.dt, *ptr,
                       *((self.g[0].ctypes.data, self.g[1].ctypes.data) if grad else (None, None)))

    def score(self, theta):
        return self._call(np.asarray(theta, float), False)

    def score_and_gradient(self, theta):
        f = self._call(np.asarray(theta, float), True)
        return f, np.concatenate([self.to_omega.T @ self.g[0], self.to_delta.T @ self.g[1]])


def random_pulse(rng):
    lo, hi = np.array(BOUNDS).T
    return rng.uniform(lo, hi)
