"""Stage 3: best pulse of every array, transfer of pulses, and the labels of each pair."""
import numpy as np

from .dataset import SPLITS
from .envdist import Environments, env_distance
from .simulate import Simulator, random_pulse

STARTS, EXTRA_STARTS = 16, 32
SOURCES_PER_TARGET = 60
LOOKALIKE = (0.3, 0.05)           # mean degree, nearest-neighbour distance (Rb)
TOLERANCES = (0.05, 0.02)


def choose_pairs(records, seed=0):
    """60 sources per target: look-alikes and same-family contrasts, the rest even in D0."""
    rng = np.random.default_rng([seed, 3])
    env = {r["id"]: Environments(np.array(r["positions"])) for r in records}
    pairs = []
    for split in SPLITS:
        side = {role: [r for r in records if (r["split"], r["role"]) == (split, role)]
                for role in ("source", "target")}
        d = np.array([[env_distance(env[a["id"]], env[b["id"]]) for a in side["source"]]
                      for b in side["target"]])
        bins = np.minimum((d / d.max() * 20).astype(int), 19)
        for t, b in enumerate(side["target"]):
            alike = [abs(a["mean_degree"] - b["mean_degree"]) <= LOOKALIKE[0]
                     and abs(a["mean_nn_distance"] - b["mean_nn_distance"]) <= LOOKALIKE[1]
                     for a in side["source"]]
            order = rng.permutation(len(side["source"]))
            tag = {k: "look-alike" for k in order if alike[k]}
            for k in order:
                if len(tag) < SOURCES_PER_TARGET // 2 and side["source"][k]["family"] == b["family"]:
                    tag.setdefault(k, "same-family")
            count = np.zeros(20, int)
            while len(tag) < SOURCES_PER_TARGET:
                left = [k for k in order if k not in tag]
                k = min(left, key=lambda k: count[bins[t, k]])
                count[bins[t, k]] += 1
                tag[k] = "even-D0"
            pairs += [{"source": a["id"], "target": b["id"], "split": split, "d0": float(d[t, k]),
                       "look_alike": bool(alike[k]), "tuned": tag.get(k)}
                      for k, a in enumerate(side["source"])]
    n = {r["id"]: r["n"] for r in records}
    equal = [p for p in pairs if p["split"] == "test" and p["tuned"] and n[p["source"]] == n[p["target"]]]
    reverse = [{**equal[k], "source": equal[k]["target"], "target": equal[k]["source"], "tuned": "reverse"}
               for k in np.sort(rng.choice(len(equal), 100, replace=False))]
    return pairs + reverse


def _runs(sim, starts):
    out = [sim.optimise(s) for s in starts]
    traces = np.full((len(out), max(len(t) for *_, t in out)), np.nan)
    for row, (*_, t) in zip(traces, out):
        row[:len(t)] = t
    return {"start": np.array(starts), "pulse": np.array([p for p, *_ in out]),
            "score": np.array([f for _, f, _ in out]), "trace": traces}


def agree(scores):
    return int(np.sum(scores >= 0.99 * scores.max())) >= 3


def optimise_array(record, turns):
    """16 random starts; 32 more unless 3 agree within 1%."""
    rng = np.random.default_rng([*record["seed"], turns])
    sim = Simulator(record["positions"], turns * np.pi)
    first = _runs(sim, [random_pulse(rng) for _ in range(STARTS)])
    if agree(first["score"]):
        return {**first, "flagged": False}
    more = _runs(sim, [random_pulse(rng) for _ in range(EXTRA_STARTS)])
    width = max(first["trace"].shape[1], more["trace"].shape[1])
    for part in (first, more):
        t = part["trace"]
        part["trace"] = np.pad(t, ((0, 0), (0, width - t.shape[1])), constant_values=np.nan)
    both = {k: np.concatenate([first[k], more[k]]) for k in first}
    return {**both, "flagged": not agree(both["score"])}


def transfer(record, turns, pulses, tune):
    """Score of each source pulse on this array, and full tuning runs for those marked."""
    sim = Simulator(record["positions"], turns * np.pi)
    reuse = np.array([sim.score(p) for p in pulses])
    return {"reuse": reuse, "tuned": np.flatnonzero(tune), **_runs(sim, [pulses[k] for k in np.flatnonzero(tune)])}


def evaluations_to(trace, target):
    """Evaluations until the target is reached, or None."""
    hit = np.flatnonzero(trace >= target)
    return int(hit[0]) + 1 if len(hit) else None


def label(opt, reuse, reference, trace, tau):
    """Outcome of one pair, by the rule of Section 3."""
    target = (1 - tau) * reference
    spent = [evaluations_to(t, target) for t in opt["trace"][:STARTS]]
    success = sum(k is not None for k in spent)
    # The proposal charges everything spent on the 16 starts. k_new_hit instead stops a
    # successful start at the target, as k_tune does.
    full = [int(np.isfinite(t).sum()) for t in opt["trace"][:STARTS]]
    k_new = sum(full) / success if success else np.inf
    k_new_hit = sum(k or f for k, f in zip(spent, full)) / success if success else None
    k_tune = None if trace is None else evaluations_to(trace, target)
    if reuse >= target:
        decision = "reuse"
    elif trace is None:
        decision = None
    else:
        decision = "tune" if k_tune is not None and k_tune < k_new else "restart"
    return {"k_tune": k_tune, "k_new": k_new if success else None, "k_new_hit": k_new_hit, "decision": decision}
