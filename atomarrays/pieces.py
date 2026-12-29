"""Stage 4, size and noise: arrays too large for exact simulation, and imperfect machines."""
import numpy as np

from .geometry import RB_UM, distances
from .simulate import Scored, Simulator

# One set of errors per shot. Assumed values, typical of current machines.
NOISE = {"doppler": 0.10,         # detuning of each atom, units of Omega_max (dephasing)
         "detuning": 0.05,        # detuning of the laser, common to all atoms
         "amplitude": 0.03,       # relative error of Omega
         "position": 0.1 / RB_UM}  # displacement of each atom in the plane


class Pieces(Scored):
    """Score of a large array: each atom simulated with its size - 1 nearest neighbours."""

    def __init__(self, positions, T, size=10):
        pos = np.asarray(positions, float)
        r = distances(pos)
        found = {}
        for i in range(len(pos)):
            near = np.argsort(np.round(r[i], 6), kind="stable")[:size]
            near = np.r_[i, near[near != i]]
            d = np.round(r[np.ix_(near, near)], 5)
            # Congruent pieces share a signature: the sorted rows of the distance matrix.
            rows = np.sort(d, axis=1)
            key = rows[0].tobytes() + rows[np.lexsort(rows.T[::-1])].tobytes()
            found.setdefault(key, [pos[near], 0])[1] += 1
        self.sims = [Simulator(p, T, centre=0) for p, _ in found.values()]
        self.weight = np.array([c for _, c in found.values()]) / len(pos)

    def score(self, theta):
        return float(self.weight @ [s.score(theta) for s in self.sims])

    def score_and_gradient(self, theta):
        f, g = zip(*(s.score_and_gradient(theta) for s in self.sims))
        return float(self.weight @ f), self.weight @ np.array(g)


def noisy_scores(positions, T, pulses, shots, rng):
    """Mean score of each pulse over machines with random errors (the same ones for all pulses)."""
    pos, total = np.asarray(positions, float), np.zeros(len(pulses))
    for _ in range(shots):
        moved = pos + NOISE["position"] * rng.normal(size=pos.shape)
        shift = NOISE["doppler"] * rng.normal(size=len(pos)) + NOISE["detuning"] * rng.normal()
        sim = Simulator(moved, T, detuning=shift)
        gain = np.r_[np.full(4, 1 + NOISE["amplitude"] * rng.normal()), np.ones(5)]
        total += [sim.score(p * gain) for p in pulses]
    return total / shots
