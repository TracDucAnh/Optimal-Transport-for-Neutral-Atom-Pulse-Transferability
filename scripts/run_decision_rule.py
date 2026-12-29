"""Side analysis, calibration split only: does a threshold on D0 save work?

Rule: reuse if D0 <= delta, otherwise tune, and restart after K_stop evaluations without success.
The stored tuning runs of Stage 3 are replayed. The answer is no, so the rule is not part of the plan.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import load  # noqa: E402
from atomarrays.evaluate import DATA, TURNS, Split, halves, threshold  # noqa: E402
from atomarrays.outcomes import STARTS, evaluations_to  # noqa: E402

OUT = DATA / "stage5" / "decision_rule_calibration.json"
COLUMNS = ("reused", "false_reuse", "evaluations", "evaluations_equal_stop", "quality", "quality_p5", "failed")


class Costs:
    """What each action costs and gives, for the pairs that were tuned."""

    def __init__(self, split, turns, tau):
        folder = DATA / "stage3" / f"{turns}pi"
        rows = load(DATA / "stage3" / f"outcomes_{turns}pi.jsonl")
        by_target = {}
        for p in rows:                               # the order in which transfer files were written
            by_target.setdefault(p["target"], []).append(p)
        at, traces, reference, new, new_hit, new_quality = [], [], [], [], [], []
        for name in split.targets:
            mine = by_target[name]
            tr, opt = np.load(folder / f"transfer_{name}.npz"), np.load(folder / f"opt_{name}.npz")
            ref = mine[0]["reference"]
            runs = opt["trace"][:STARTS]
            hit = [evaluations_to(t, (1 - tau) * ref) for t in runs]
            full = np.isfinite(runs).sum(1)
            wins = [(k, t) for k, t in zip(hit, runs) if k]
            cost = full.sum() / max(len(wins), 1)
            cost_hit = sum(k or f for k, f in zip(hit, full)) / max(len(wins), 1)
            quality = np.mean([t[k - 1] for k, t in wins]) if wins else np.nanmax(runs)
            for k, trace in zip(tr["tuned"], tr["trace"]):
                p = mine[k]
                if p["split"] != split.name or p["tuned"] == "reverse":
                    continue
                at.append((split.row[name], split.col[p["source"]]))
                best = np.fmax.accumulate(np.pad(trace, (0, 150 - len(trace)), constant_values=np.nan)) / ref
                traces.append(best)
                reference.append(int(np.isfinite(trace).sum()))
                new.append(cost)
                new_hit.append(cost_hit)
                new_quality.append(quality / ref)
        self.at = tuple(np.array(at).T)
        self.best = np.array(traces)                 # best score so far / reference, 150 columns
        self.length = np.array(reference)            # evaluations until the optimiser stopped
        self.new, self.new_hit, self.new_quality = map(np.array, (new, new_hit, new_quality))
        self.tau, self.loss = tau, split.loss[turns][self.at]
        reached = self.best >= 1 - tau
        self.k_tune = np.where(reached.any(1), reached.argmax(1) + 1, 10**6)

    def play(self, reuse, tune, k_stop, restart_cost=None):
        """Evaluations and final quality per pair. After k_stop without success: restart.
        k_stop=None tunes until the optimiser stops and never restarts."""
        new = self.new if restart_cost is None else restart_cost
        limit = self.length if k_stop is None else np.minimum(k_stop, self.length)
        won = self.k_tune <= limit
        spent = np.where(won, self.k_tune, limit)
        quality = self.best[np.arange(len(spent)), np.maximum(spent, 1) - 1]
        if k_stop is not None:
            spent = np.where(won, spent, limit + new)
            quality = np.where(won, quality, np.maximum(quality, self.new_quality))
        cost = np.where(reuse, 0, np.where(tune, spent, new))
        return cost, np.where(reuse, 1 - self.loss, np.where(tune, quality, self.new_quality))

    def best_k_stop(self, pairs):
        """The K_stop with the lowest mean cost over these pairs, if none were reused."""
        none, every = np.zeros(len(self.loss), bool), np.ones(len(self.loss), bool)
        costs = [self.play(none, every, k)[0][pairs].mean() for k in range(1, 151)]
        return int(np.argmin(costs)) + 1

    def best_tune_limit(self, signal, reuse, pairs, k_stop):
        """Second threshold: above it, restart at once. Lowest mean cost on these pairs."""
        limits = np.r_[np.quantile(signal[pairs], np.linspace(0, 1, 41)), np.inf]
        costs = [self.play(reuse, signal <= x, k_stop)[0][pairs].mean() for x in limits]
        return float(limits[len(limits) - 1 - int(np.argmin(costs[::-1]))])


def summary(costs, held, reuse, tune, k_stop, play=None):
    cost, quality = play or costs.play(reuse, tune, k_stop)
    equal = cost if play else costs.play(reuse, tune, k_stop, costs.new_hit)[0]
    r = reuse[held]
    return [r.mean(), (costs.loss[held][r] > costs.tau).mean() if r.any() else 0.0, cost[held].mean(),
            equal[held].mean(), quality[held].mean(), np.percentile(quality[held], 5),
            (quality[held] < 1 - costs.tau).mean()]


def fit(split, costs, turns, all_fit, fit_pairs):
    """Everything the rules need, from calibration pairs only."""
    good = split.loss[turns] <= costs.tau
    out = {"k_stop": costs.best_k_stop(fit_pairs)}
    for s in ("D0", "two_numbers"):
        out[s] = threshold(split.signal[s][all_fit], good[all_fit])
    d = split.signal["D0"][costs.at]
    out["tune_limit"] = costs.best_tune_limit(d, d <= out["D0"], fit_pairs, out["k_stop"])
    # The generic pulse: the calibration source with the smallest mean loss on calibration targets
    loss = np.where(all_fit, split.loss[turns], np.nan)
    use = np.flatnonzero(all_fit.any(0))
    out["generic"] = str(split.sources[use[np.nanmean(loss[:, use][all_fit.any(1)], axis=0).argmin()]])
    return out


def policies(split, costs, held, f, generic_loss):
    none, every = np.zeros(len(costs.loss), bool), np.ones(len(costs.loss), bool)
    d, two = split.signal["D0"][costs.at], split.signal["two_numbers"][costs.at]
    g = generic_loss[costs.at[0]]
    return {
        "always reuse": summary(costs, held, every, none, None),
        "always tune": summary(costs, held, none, every, None),
        "always restart": summary(costs, held, none, none, None),
        "generic pulse": [1.0, (g[held] > costs.tau).mean(), 0.0, 0.0, 1 - g[held].mean(),
                          np.percentile(1 - g[held], 5), (g[held] > costs.tau).mean()],
        "tune, then restart": summary(costs, held, none, every, f["k_stop"]),
        "rule with D0": summary(costs, held, d <= f["D0"], every, f["k_stop"]),
        "rule with two numbers": summary(costs, held, two <= f["two_numbers"], every, f["k_stop"]),
        "rule with D0, two thresholds": summary(costs, held, d <= f["D0"], d <= f["tune_limit"], f["k_stop"]),
    }


def one_duration(job):
    turns, tau = job
    split = Split("calibration")
    costs, runs = Costs(split, turns, tau), []
    for half, held in halves(split.alike.shape, 100):
        f = fit(split, costs, turns, half, half[costs.at])
        g = split.loss[turns][:, split.col[f["generic"]]]
        runs.append(policies(split, costs, held[costs.at], f, g))
    return f"{turns}pi_{tau}", {k: dict(zip(COLUMNS, map(float, np.median([r[k] for r in runs], axis=0)))) for k in runs[0]}


if __name__ == "__main__":
    with Pool(6) as pool:
        results = dict(pool.map(one_duration, [(t, tau) for tau in (0.05, 0.02) for t in TURNS], 1))
    OUT.write_text(json.dumps(results, indent=1))
    for key, table in results.items():
        print(f"\n=== {key}\n{'':30s}" + "".join(f"{c:>24s}" for c in COLUMNS))
        for k, v in table.items():
            print(f"{k:30s}" + "".join(f"{v[c]:24.3f}" for c in COLUMNS))
