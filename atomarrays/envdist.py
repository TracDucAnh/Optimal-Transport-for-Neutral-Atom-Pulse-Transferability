"""Environment transport D_0 (proposal, eqs. fgw and c), from positions only.

An array is a distribution over environments; when several atoms tie for the last places,
the atom's mass is shared over the choices.
"""
import ctypes
from itertools import combinations

import numpy as np
import ot

from . import native
from .geometry import distances, interaction

M = 6                                   # atoms per environment, fixed in the pilot
MODES = {"max": 0, "one": 1, "centre": 2}     # the weight w_kl

_costs = native.load("envcost.c").env_costs
_costs.restype = None
_costs.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_int, ctypes.c_void_p] * 2 + [ctypes.c_void_p]


def env_costs(a, b, weight="max"):
    """Matrix of c(E, E') between two stacks of environments (K matrices, centre first)."""
    out = np.empty((len(a), len(b)))
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    _costs(a.shape[1], MODES[weight], len(a), a.ctypes.data, len(b), b.ctypes.data, out.ctypes.data)
    return out


class Environments:
    """Distinct environments of an array: K matrices, their mass, and the share of each atom."""

    def __init__(self, pos, m=M):
        r, K = distances(pos), interaction(pos)
        n = len(pos)
        # Fewer atoms than m: fill up with atoms infinitely far away (K = 0).
        fill, m = max(m - n, 0), min(m, n)
        blocks, atom, mass = [], [], []
        for i in range(n):
            others = np.delete(np.arange(n), i)
            others = others[np.argsort(r[i, others], kind="stable")]
            d = r[i, others]
            last = d[m - 2]
            sure, tied = others[d < last - 1e-6], others[abs(d - last) <= 1e-6]
            choices = list(combinations(tied, m - 1 - len(sure)))
            for c in choices:
                e = np.r_[i, sure, c].astype(int)
                blocks.append(K[np.ix_(e, e)])
                atom.append(i)
                mass.append(1 / len(choices))
        blocks = np.pad(np.array(blocks), ((0, 0), (0, fill), (0, fill)))
        blocks[:, range(m, m + fill), range(m, m + fill)] = 1
        # Merge equal environments: same couplings to the centre, then zero cost.
        key = np.round(np.sort(blocks[:, 0, 1:], axis=1), 6)
        kinds, group = [], np.empty(len(blocks), int)
        for x in range(len(blocks)):
            for g, y in enumerate(kinds):
                if (abs(key[x] - key[y]) < 3e-6).all() and env_costs(blocks[x:x + 1], blocks[y:y + 1])[0, 0] < 1e-5:
                    group[x] = g
                    break
            else:
                group[x] = len(kinds)
                kinds.append(x)
        self.k = blocks[kinds]
        self.share = np.zeros((n, len(kinds)))          # rows: atoms, each summing to 1
        np.add.at(self.share, (atom, group), mass)
        self.mass = self.share.mean(0)
        # Cheap lower bound on D_0: L1 distance between these mean vectors.
        self.profile = self.mass @ np.sort(self.k[:, 0, 1:], axis=1)


def env_distance(a, b, weight="max"):
    return float(ot.emd2(a.mass / a.mass.sum(), b.mass / b.mass.sum(), env_costs(a.k, b.k, weight)))
