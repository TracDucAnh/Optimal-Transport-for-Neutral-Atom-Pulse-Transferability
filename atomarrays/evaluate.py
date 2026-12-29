"""Stage 4: bring distances and outcomes together.

Everything is a (target, source) matrix for one split. Intervals resample arrays, never pairs.
"""
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .dataset import load
from .transport import SIGNALS

DATA = Path(__file__).resolve().parents[1] / "data"
TURNS = (1, 2, 3)
PRECISION = 0.90                  # share of "reuse" decisions that must be right
CLASSES = ("lines", "regular", "irregular", "clustered", "sparse")


class Split:
    """Distances, look-alike mask, array properties and losses of one split."""

    def __init__(self, name, spreads=None):
        z = np.load(DATA / "stage2" / "distances.npz")
        self.name, self.targets, self.sources = name, z[f"{name}/targets"], z[f"{name}/sources"]
        self.signal = {s: z[f"{name}/{s}"] for s in SIGNALS}
        by_id = {r["id"]: r for r in load(DATA / "arrays.jsonl")}
        self.target_class, self.source_class = (
            np.array([by_id[i]["class"] for i in ids]) for ids in (self.targets, self.sources))
        self.target_n = np.array([by_id[i]["n"] for i in self.targets])
        # Two-number rule: each difference divided by its spread, then added.
        parts = ("mean_degree", "nn_distance")
        self.spreads = spreads or {s: float(self.signal[s].std()) for s in parts}
        self.signal["two_numbers"] = sum(self.signal[s] / self.spreads[s] for s in parts)
        self.row = {i: k for k, i in enumerate(self.targets)}
        self.col = {i: k for k, i in enumerate(self.sources)}
        self.loss, self.alike = {}, np.zeros((len(self.targets), len(self.sources)), bool)
        for t in TURNS:
            self.loss[t] = np.full(self.alike.shape, np.nan)
            for p in load(DATA / "stage3" / f"outcomes_{t}pi.jsonl"):
                if p["split"] == name and p["tuned"] != "reverse":
                    at = self.row[p["target"]], self.col[p["source"]]
                    self.loss[t][at], self.alike[at] = p["loss"], p["look_alike"]
            assert np.isfinite(self.loss[t]).all()


def auc(signal, good, weight):
    """P(a reusable pair has the smaller signal); ties count half. Many weights at once:
    weight has shape (repeats, pairs)."""
    order = np.argsort(signal, kind="stable")
    s, g, w = signal[order], good[order], np.atleast_2d(weight)[:, order]
    first = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    a, b = np.add.reduceat(w * g, first, axis=1), np.add.reduceat(w * ~g, first, axis=1)
    above = b.sum(1, keepdims=True) - np.cumsum(b, axis=1) + b / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return (above * a).sum(1) / (a.sum(1) * b.sum(1))


def resampled_weights(shape, mask, repeats, rng):
    """Bootstrap over targets and sources: weight of each pair in each repeat."""
    t, s = np.nonzero(mask)
    draw = lambda n: np.array([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(repeats)])  # noqa: E731
    return (draw(shape[0])[:, t] * draw(shape[1])[:, s]).astype(np.float32)


def auc_table(split, turns, tau, names, mask, repeats=1000, seed=0):
    """{signal: (auc, low, high)} and the bootstrap samples, on common resamples."""
    good = split.loss[turns][mask] <= tau
    w = resampled_weights(mask.shape, mask, repeats, np.random.default_rng(seed))
    boot = {n: auc(split.signal[n][mask], good, w) for n in names}
    one = np.ones((1, len(good)))
    return {n: (float(auc(split.signal[n][mask], good, one)[0]), *np.nanpercentile(boot[n], [2.5, 97.5]))
            for n in names}, boot


def spearman(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def threshold(signal, good, precision=PRECISION):
    """Largest delta for which at least this share of pairs with signal <= delta is reusable."""
    order = np.argsort(signal, kind="stable")
    s, share = signal[order], np.cumsum(good[order]) / np.arange(1, len(order) + 1)
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    ok = np.flatnonzero((share >= precision) & last_of_tie)
    return float(s[ok[-1]]) if len(ok) else -np.inf


def rule_quality(signal, good, delta):
    """(share of reuse decisions that are right, coverage)."""
    said = signal <= delta
    return (float(good[said].mean()) if said.any() else np.nan), float(said.mean())


def halves(shape, repeats, seed=0):
    """Random halves of the arrays: masks of calibration pairs and of held-out pairs."""
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        t, s = (rng.permutation(n) < n // 2 for n in shape)
        yield np.outer(t, s), np.outer(~t, ~s)
