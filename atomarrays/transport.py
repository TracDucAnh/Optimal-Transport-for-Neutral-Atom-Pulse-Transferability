"""Stage 2: every distance and simple descriptor between two arrays, from positions only."""
import warnings

import numpy as np
import ot
from scipy.stats import wasserstein_distance

from .envdist import M, Environments, env_costs, env_distance
from .geometry import distances, interaction

SIZES = (3, 4, 5, 7, 8, 9)        # ablation of the environment size, next to m = 6
ALPHAS = (0.25, 0.5, 0.75)        # weight of the global term in FGW
KEPT = (0.9, 0.8)                 # mass that partial FGW must move
GW_STARTS, FGW_STARTS, PARTIAL_STARTS = 200, 20, 10

DESCRIPTORS = ("mean_degree", "nn_distance", "w1_degree", "w1_nn_distance", "w1_couplings")
TRANSPORT = ("D0", "GW", *(f"FGW_{a}" for a in ALPHAS), *(f"PFGW_{s}" for s in KEPT))
ABLATIONS = (*(f"D0_m{m}" for m in SIZES), "D0_weight_one", "D0_weight_centre")
SIGNALS = TRANSPORT + ABLATIONS + DESCRIPTORS


class Array:
    """What the distances need to know about one array, computed once."""

    def __init__(self, positions):
        pos = np.asarray(positions, float)
        self.n = len(pos)
        self.K = interaction(pos)
        self.p = np.full(self.n, 1 / self.n)
        self.env = {m: Environments(pos, m) for m in (M, *SIZES)}
        self.degree = self.K.sum(1) - 1
        self.nn = (distances(pos) + np.diag(np.full(self.n, np.inf))).min(1)
        self.couplings = self.K[np.triu_indices(self.n, 1)]


def atom_costs(a, b):
    """Cost between atoms: transport between their environments (more than one if tied)."""
    c = env_costs(a.k, b.k)
    out = a.share @ c @ b.share.T                    # exact if either atom has one environment
    for i in np.flatnonzero((a.share > 0).sum(1) > 1):
        for j in np.flatnonzero((b.share > 0).sum(1) > 1):
            x, y = np.flatnonzero(a.share[i]), np.flatnonzero(b.share[j])
            p, q = a.share[i, x], b.share[j, y]
            out[i, j] = ot.emd2(p / p.sum(), q / q.sum(), np.ascontiguousarray(c[np.ix_(x, y)]))
    return out


def _best(solve, starts):
    """Smallest value over the starting plans, and its plan. These problems are not convex."""
    best = (np.inf, None)
    for g in starts:
        value, log = solve(g)
        if value < best[0]:
            best = (float(value), log["T"])
    return best


def _random_plans(a, b, count, rng):
    return [ot.emd(a.p, b.p, rng.random((a.n, b.n))) for _ in range(count)]


def compare(a, b, seed=0):
    """All signals between two arrays, as a dictionary."""
    rng = np.random.default_rng(seed)
    out = {"D0": env_distance(a.env[M], b.env[M])}
    for m in SIZES:
        out[f"D0_m{m}"] = env_distance(a.env[m], b.env[m])
    for weight in ("one", "centre"):
        out[f"D0_weight_{weight}"] = env_distance(a.env[M], b.env[M], weight)

    cost = atom_costs(a.env[M], b.env[M])
    env_plan, product = ot.emd(a.p, b.p, cost), np.outer(a.p, b.p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["GW"], gw_plan = _best(
            lambda g: ot.gromov.gromov_wasserstein2(a.K, b.K, a.p, b.p, "square_loss", G0=g, log=True),
            [env_plan, product, *_random_plans(a, b, GW_STARTS - 2, rng)])
        fgw_plan = env_plan
        for alpha in ALPHAS:
            out[f"FGW_{alpha}"], fgw_plan = _best(
                lambda g: ot.gromov.fused_gromov_wasserstein2(cost, a.K, b.K, a.p, b.p, "square_loss",
                                                              alpha=alpha, G0=g, log=True),
                [fgw_plan, env_plan, gw_plan, product, *_random_plans(a, b, FGW_STARTS - 4, rng)])
        for s in KEPT:
            out[f"PFGW_{s}"], _ = _best(
                lambda g: ot.gromov.partial_fused_gromov_wasserstein2(cost, a.K, b.K, a.p, b.p, m=s, alpha=0.5,
                                                                      G0=s * g, log=True),
                [env_plan, gw_plan, product, *_random_plans(a, b, PARTIAL_STARTS - 3, rng)])

    out["mean_degree"] = abs(a.degree.mean() - b.degree.mean())
    out["nn_distance"] = abs(a.nn.mean() - b.nn.mean())
    out["w1_degree"] = wasserstein_distance(a.degree, b.degree)
    out["w1_nn_distance"] = wasserstein_distance(a.nn, b.nn)
    out["w1_couplings"] = wasserstein_distance(a.couplings, b.couplings)
    return {k: float(v) for k, v in out.items()}
