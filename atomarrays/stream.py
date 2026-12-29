"""A library that starts empty and grows while arrays arrive one after another.

A stream is a row of indices into the 600 arrays; all streams run at once. `optimise[s, t]` says that
stream s optimised a new pulse at step t and stored it. Otherwise the array gets a stored pulse.
"""
import numpy as np

LENGTH = 100
KINDS = ("mixed", "focused", "shift", "growing")


def draw_streams(kind, family, cls, n, usable, count, rng):
    """`count` streams of LENGTH different arrays out of `usable`."""
    out = []
    for _ in range(count):
        if kind == "mixed":
            s = rng.permutation(usable)[:LENGTH]
        elif kind == "focused":                    # two families give 60% of the arrays
            pair = rng.choice(np.unique(family), 2, replace=False)
            inside = np.isin(family[usable], pair)
            a = rng.permutation(usable[inside])[:60]
            s = rng.permutation(np.r_[a, rng.permutation(usable[~inside])[:LENGTH - len(a)]])
        elif kind == "shift":                      # one class, then another
            a, b = rng.choice(np.unique(cls), 2, replace=False)
            s = np.r_[tuple(rng.permutation(usable[cls[usable] == c])[:LENGTH // 2] for c in (a, b))]
        else:                                      # small arrays first
            s = rng.permutation(usable)[:LENGTH]
            s = s[np.argsort(n[s], kind="stable")]
        out.append(s)
    return np.array(out)


def run(streams, distance, loss, own, decide):
    """Loss and `optimise` of every step. `decide(t, near, lost)` returns a mask over streams, from the
    distance to the nearest stored array (inf if nothing is stored) and the loss its pulse would give (known
    only to the ceiling, which cheats). The first array is always optimised."""
    rows = np.arange(len(streams))
    stored, got = np.zeros(streams.shape, bool), np.empty(streams.shape)
    for t in range(streams.shape[1]):
        x = streams[:, t]
        d = np.where(stored, distance[x[:, None], streams], np.inf)
        k = d.argmin(1)
        lost = loss[x, streams[rows, k]]
        new = np.isinf(d[rows, k]) | decide(t, d[rows, k], lost)
        got[:, t] = np.where(new, own[x], lost)
        stored[:, t] = new
    return got, stored
