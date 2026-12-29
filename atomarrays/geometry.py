"""Units, interaction matrix, graph and descriptors of an array.

All lengths are in units of the blockade radius Rb unless a name ends in _um.
"""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

RB_UM = 7.2                       # Rydberg level 60, Omega_max/2pi = 1 MHz
MIN_DIST = 5.0 / RB_UM            # AnalogDevice: atoms at least 5 um apart
MAX_RADIUS = 38.0 / RB_UM         # AnalogDevice: at most 38 um from the centre
MAX_GAP = 1.2                     # largest gap allowed in the connected classes


def distances(pos):
    return cdist(pos, pos)


def interaction(pos):
    """K_ij = V_ij / (1 + V_ij) with V_ij = r_ij^-6, and K_ii = 1."""
    return 1.0 / (1.0 + distances(pos) ** 6)


def edges(pos, cutoff=1.0):
    """Blockade graph: pairs (i, j), i < j, no further apart than cutoff."""
    r = distances(pos)
    i, j = np.nonzero(np.triu(r <= cutoff + 1e-9, 1))
    return np.stack([i, j], axis=1)


def is_connected(pos, cutoff):
    return connected_components(distances(pos) <= cutoff + 1e-9, directed=False)[0] == 1


def fits_device(pos):
    """Spacing and field of AnalogDevice. Arrays above 14 atoms are only ever simulated in
    pieces (Stage 4), and may be larger than the field."""
    r = distances(pos)[np.triu_indices(len(pos), 1)]
    return r.min() >= MIN_DIST and (len(pos) > 14 or np.linalg.norm(pos, axis=1).max() <= MAX_RADIUS)


def descriptors(pos):
    """Degree is the continuous one, sum_j K_ij, not the edge count."""
    degree = interaction(pos).sum(1) - 1.0
    r = distances(pos) + np.diag(np.full(len(pos), np.inf))
    return {
        "mean_degree": float(degree.mean()),
        "std_degree": float(degree.std()),
        "mean_nn_distance": float(r.min(1).mean()),
    }
