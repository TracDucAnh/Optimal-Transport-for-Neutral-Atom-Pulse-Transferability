"""Stage 5: which stored pulse should a new array get?

A chooser gives, for every target, an ordered list of candidate sources (columns of the loss
matrix). Trying the first k and keeping the best costs k evaluations on the target.
"""
import numpy as np

SIGNAL_CHOOSERS = ("D0", "two_numbers", "w1_degree", "GW")
LONGEST = 10                      # longest list of candidates


def fixed_list(loss, k=LONGEST):
    """The same k sources for everyone: greedily, the mean loss of the best of them is smallest.
    The first one is the generic pulse. This is the fair rival of a list chosen per target."""
    chosen, best = [], np.full(len(loss), np.inf)
    for _ in range(k):
        means = np.minimum(best[:, None], loss).mean(0)
        means[chosen] = np.inf
        chosen.append(int(means.argmin()))
        best = np.minimum(best, loss[:, chosen[-1]])
    return chosen


def fixed_list_left_out(loss, k=LONGEST):
    """The same, but for every target the list is made from the other targets only."""
    return np.array([fixed_list(np.delete(loss, i, 0), k) for i in range(len(loss))])


def nearest(signal, allowed=None, k=LONGEST):
    d = signal if allowed is None else np.where(allowed, signal, np.inf)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def random_lists(shape, repeats, seed=0, k=LONGEST):
    rng = np.random.default_rng([seed, 5])
    return [np.array([rng.permutation(shape[1])[:k] for _ in range(shape[0])]) for _ in range(repeats)]


def with_generic(near, fixed):
    """The generic pulse first, then the nearest sources."""
    return np.array([[g, *[c for c in row if c != g]][:near.shape[1]] for g, row in zip(fixed[:, 0], near)])


def best_of(loss, lists, k):
    """Loss per target after trying the first k candidates."""
    return np.take_along_axis(loss, lists[:, :k], 1).min(1)


def compare(values, tau, base="D0", repeats=5000, seed=0):
    """Mean loss and share served of each chooser, and its extra loss against `base`.
    Intervals resample the targets, for this library of sources."""
    n = len(values[base])
    draw, out = np.random.default_rng(seed).integers(n, size=(repeats, n)), {}
    for name, x in values.items():
        extra = x - values[base]
        out[name] = {"mean_loss": float(x.mean()), "served": float((x <= tau).mean()),
                     "loss_p90": float(np.percentile(x, 90)),
                     f"extra_loss_vs_{base}": [float(extra.mean()), *np.percentile(extra[draw].mean(1), [2.5, 97.5])]}
    return out


def library_curve(loss, signal, tau, sizes=(5, 10, 20, 50), repeats=200, seed=0):
    """Share of targets served by the nearest source, for random libraries of fewer sources."""
    rng, i, out = np.random.default_rng(seed), np.arange(len(loss)), {}
    for k in sizes:
        served = {s: [] for s in SIGNAL_CHOOSERS[:3]}
        for _ in range(repeats):
            pick = rng.choice(loss.shape[1], k, replace=False)
            for s in served:
                served[s].append((loss[i, pick[signal[s][:, pick].argmin(1)]] <= tau).mean())
        out[str(k)] = {s: float(np.mean(v)) for s, v in served.items()}
    return out


# ---------------------------------------------------------------- choose, then tune
BUDGET = 160                      # evaluations followed: 10 candidates and a full tuning run


def progress(tried, trace):
    """Best score after each evaluation: the candidates one by one, then tuning from the best.
    The first point of the tuning run repeats that candidate and is not charged again."""
    scores = np.r_[tried, trace[np.isfinite(trace)][1:]][:BUDGET]
    spent = len(scores)
    best = np.maximum.accumulate(scores)
    return np.r_[best, np.full(BUDGET - spent, best[-1])], spent


def cost(best, spent, target):
    """(evaluations until the target is reached, or all that were spent; reached?)"""
    hit = np.flatnonzero(best >= target)
    return (int(hit[0]) + 1, True) if len(hit) else (spent, False)
