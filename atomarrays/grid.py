"""Stage 6: atoms on the 11 x 18 grid of Kim et al. (2024), and what predicts their excitation.

A prediction has two layers. The first gives a rate from what the atom sees: its m-atom environment,
or its degree. The second, the same for every predictor, is a logistic fit with one offset per site and one
slope per row. It absorbs the detection errors of each site and the Rabi frequency of each row, so that a
predictor gains nothing by merely knowing where the atom sits.
"""
import ctypes

import numpy as np

from . import native

ROWS, COLS, SPACING = 11, 18, 6.0                          # spacing in um
SITES = ROWS * COLS
C6 = 1023e3                                                # MHz um^6, 71S (paper)
RABI = np.array([0.961, 1.09, 1.23, 1.34, 1.41, 1.41, 1.35, 1.23, 1.09, 0.962, 0.856])     # MHz, per row (Table 1)
SWEEP = {**{k: k / 10 for k in range(1, 11)}, **{k: 1 + (k - 10) / 2 for k in range(11, 19)}}     # us, experiments 1-18
SIZES = (1, 2, 3, 4, 6, 9, 13)
FOLDS = 5                                                  # as in gridenv.c
KAPPAS = (3, 10, 30, 100, 300, 1000)
ROW = np.arange(SITES) // COLS

_lib = native.load("gridenv.c")
_lib.environment_rate.restype = ctypes.c_long
_lib.environment_rate.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_double] + \
    [ctypes.c_void_p] * 2
_lib.site_environments.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 4 + [ctypes.c_void_p]


def folds(learn, judged):
    """Flags of shots: 0 if only judged, else the fold of a training shot."""
    return np.r_[np.arange(learn) % FOLDS + 1, np.zeros(judged, int)].astype(np.uint8)


def positions(shot):
    """Positions in um of the filled sites of one shot."""
    s = np.flatnonzero(shot)
    return SPACING * np.c_[s % COLS, s // COLS].astype(float)


def site_environments(shot, site, m, rows=ROWS, cols=COLS):
    """Environments of one atom as canonical bit masks of the 7 x 7 window; each has equal weight."""
    shot, out = np.ascontiguousarray(shot, np.uint8), np.empty(70, np.uint64)
    n = _lib.site_environments(shot.ctypes.data, rows, cols, site, m, out.ctypes.data)
    return out[:n]


def environment_rate(load, hit, train, m, kappa, prev, rows=ROWS, cols=COLS):
    load, hit, train = (np.ascontiguousarray(x, np.uint8) for x in (load, hit, train))
    prev, rate = np.ascontiguousarray(prev, np.float32), np.zeros(load.shape, np.float32)
    kinds = _lib.environment_rate(len(load), rows, cols, load.ctypes.data, hit.ctypes.data, train.ctypes.data, m,
                                  kappa, prev.ctypes.data, rate.ctypes.data)
    return rate, kinds


def couplings():
    """K_ij between all sites, with the Rabi frequency of the row of i."""
    p = SPACING * np.c_[np.arange(SITES) % COLS, ROW]
    r6 = ((p[:, None] - p[None]) ** 2).sum(-1) ** 3
    V = np.divide(C6 / RABI[ROW][:, None], r6, out=np.zeros_like(r6), where=r6 > 0)
    return V / (1 + V)


def degree_rate(load, hit, train, bins=300):
    """Rate given the degree of the atom: mean of the training atoms in bins of equal content."""
    degree = load.astype(np.float32) @ couplings().T.astype(np.float32)
    atoms = load.astype(bool)
    learn = atoms & (train > 0)[:, None]
    edges = np.unique(np.quantile(degree[learn], np.linspace(0, 1, bins + 1)[1:-1]))
    b, rate = np.searchsorted(edges, degree), np.zeros(load.shape, np.float32)
    for fold in range(FOLDS + 1):                          # 0: judged shots, learned from all folds
        other = learn & (train != fold)[:, None]
        n = np.bincount(b[other], minlength=len(edges) + 1)
        h = np.bincount(b[other], hit[other], minlength=len(edges) + 1)
        rate[train == fold] = ((h + 1) / (n + 2))[b[train == fold]]
    return rate


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def calibrate(rate, load, hit, train, steps=8):
    """Second layer: logit p = offset of the site + slope of the row * logit(rate). rate=None: offsets only."""
    atoms = load.astype(bool)
    learn = atoms & (train > 0)[:, None]
    x = np.zeros(load.shape) if rate is None else _logit(rate)
    shot, site = np.nonzero(learn)
    row, z, y = ROW[site], x[learn] - x[learn].mean(), hit[learn].astype(float)
    centre, k = x[learn].mean(), SITES + ROWS
    w = np.zeros(k)
    w[:SITES] = _logit(np.bincount(site, y, SITES) / np.maximum(np.bincount(site, minlength=SITES), 1))
    if rate is not None:
        for _ in range(steps):
            p = 1 / (1 + np.exp(-(w[site] + w[SITES + row] * z)))
            v, g = p * (1 - p), y - p
            H, G = np.zeros((k, k)), np.r_[np.bincount(site, g, SITES), np.bincount(row, g * z, ROWS)]
            i = np.arange(SITES)
            H[i, i] = np.bincount(site, v, SITES)
            H[i, SITES + ROW] = H[SITES + ROW, i] = np.bincount(site, v * z, SITES)
            H[range(SITES, k), range(SITES, k)] = np.bincount(row, v * z * z, ROWS)
            step = np.linalg.solve(H + 1e-3 * np.eye(k), G)
            w += step
            if abs(step).max() < 1e-6:
                break
    return 1 / (1 + np.exp(-(w[:SITES] + w[SITES + ROW] * (x - centre))))


def shot_loss(p, load, hit):
    """Summed log loss (in bits) of each shot."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(np.where(hit, np.log2(p), np.log2(1 - p)) * load).sum(1)


def reach(gain, sizes=SIZES, share=0.9):
    """Atoms needed for a share of the gain of the largest environment, by linear interpolation."""
    gain = np.asarray(gain) / gain[-1]
    k = int(np.argmax(gain >= share))
    if k == 0:
        return float(sizes[0])
    return sizes[k - 1] + (share - gain[k - 1]) / (gain[k] - gain[k - 1]) * (sizes[k] - sizes[k - 1])
