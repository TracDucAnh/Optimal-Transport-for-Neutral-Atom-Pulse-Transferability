"""New targets, made after the test split was spent: same families, new seed, judged with the two
existing libraries of 100 sources. Used by scripts/run_fresh.py and scripts/modal_fresh.py."""
import warnings

import numpy as np
import ot
from scipy.stats import wasserstein_distance

from .dataset import CLASS_TOTALS, LEAK_D0, ROLE_SIZES, _bin
from .envdist import M, Environments, env_distance
from .families import FAMILIES
from .outcomes import _runs, optimise_array
from .simulate import Simulator
from .transport import GW_STARTS, _best, _random_plans, atom_costs

SIGNALS = ("D0", "GW", "mean_degree", "nn_distance", "w1_degree")


def quotas():
    """Half of the original class totals: 200 targets."""
    out = {}
    for cls, total in CLASS_TOTALS.items():
        names = [f for f, (c, _) in FAMILIES.items() if c == cls]
        out |= {f: total // 2 // len(names) + (k < total // 2 % len(names)) for k, f in enumerate(names)}
    return out


def select(pool, old_targets, seed):
    """Fill the same grid as dataset.select, with no array within LEAK_D0 of an old target: the
    generic pulse, the fixed list and the cut were chosen on those. Old sources are the library, so
    closeness to them is what is being tested and is not limited."""
    rng = np.random.default_rng([seed, 999])
    old = [Environments(np.array(r["positions"])) for r in old_targets]
    old_profile, kept = np.array([e.profile for e in old]), []
    for family, count in quotas().items():
        mine = [r for r in pool if r["family"] == family]
        deg, std = (_bin(np.array([r[k] for r in mine])) for k in ("mean_degree", "std_degree"))
        free = []
        for i, r in enumerate(mine):
            e = Environments(np.array(r["positions"]))
            near = np.flatnonzero(abs(old_profile - e.profile).sum(1) < LEAK_D0)
            if r["n"] in ROLE_SIZES["target"] and all(env_distance(e, old[j]) >= LEAK_D0 for j in near):
                free.append(i)
        if len(free) < count:
            raise RuntimeError(f"{family}: {len(free)} candidates for {count} places")
        got = []
        for _ in range(count):
            i = min(free, key=lambda i: (sum(mine[j]["n"] == mine[i]["n"] for j in got),
                                         sum(deg[j] == deg[i] and std[j] == std[i] for j in got),
                                         sum(deg[j] == deg[i] for j in got), sum(std[j] == std[i] for j in got),
                                         rng.random()))
            free.remove(i)
            got.append(i)
        kept += [{**mine[i], "id": "new-" + mine[i]["id"], "split": "fresh", "role": "target"} for i in sorted(got)]
    return kept


def signals(a, b, seed):
    """The five signals the choosers use, computed exactly as in transport.compare."""
    rng = np.random.default_rng(seed)
    cost = atom_costs(a.env[M], b.env[M])
    starts = [ot.emd(a.p, b.p, cost), np.outer(a.p, b.p), *_random_plans(a, b, GW_STARTS - 2, rng)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gw, _ = _best(lambda g: ot.gromov.gromov_wasserstein2(a.K, b.K, a.p, b.p, "square_loss", G0=g, log=True), starts)
    return [env_distance(a.env[M], b.env[M]), gw, abs(a.degree.mean() - b.degree.mean()),
            abs(a.nn.mean() - b.nn.mean()), wasserstein_distance(a.degree, b.degree)]


def simulate(record, turns, pulses, tuned):
    """Best pulse from random starts, score of every stored pulse, tuning from the chosen ones."""
    opt = optimise_array(record, turns)
    sim = Simulator(record["positions"], turns * np.pi)
    runs = _runs(sim, [pulses[k] for k in tuned])
    return {"reuse": np.array([sim.score(p) for p in pulses]), "tuned": np.array(tuned), "flagged": opt["flagged"],
            "tuned_score": runs["score"], "tuned_trace": runs["trace"],
            **{f"opt_{k}": opt[k] for k in ("pulse", "score", "trace")}}
