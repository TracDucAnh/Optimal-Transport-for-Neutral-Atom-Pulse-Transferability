"""Stage 1: draw a pool of candidates, then keep 400 arrays that obey the proposal's rules."""
import json

import numpy as np

from .envdist import Environments, env_distance
from .families import FAMILIES, draw, sizes_of
from .geometry import RB_UM, descriptors, distances, edges

CANDIDATES = 120                  # per family
CLASS_TOTALS = {"lines": 80, "regular": 100, "irregular": 100, "clustered": 70, "sparse": 50}
SPLITS = ("calibration", "test")
ROLE_SIZES = {"source": (6, 8, 10), "target": (8, 10, 12, 14)}
LEAK_D0 = 0.1
BINS = 4                          # bins per descriptor when filling the grid


def make_record(family, index, seed, pos, params, parent):
    e, r = edges(pos), distances(pos)
    return {
        "id": f"{family}-{index:03d}", "family": family, "class": FAMILIES[family][0],
        "n": len(pos), "seed": seed, "params": params, "parent": parent,
        "positions": pos.tolist(), "positions_um": np.round(pos * RB_UM, 6).tolist(),
        "edges": e.tolist(), "edge_lengths": np.round(r[e[:, 0], e[:, 1]], 9).tolist(),
        **descriptors(pos),
    }


def generate_pool(master_seed):
    """120 valid arrays per family, sizes in equal shares."""
    pool = {}
    for f, family in enumerate(FAMILIES):
        sizes, pool[family] = sizes_of(family), []
        for index in range(CANDIDATES):
            n, seed = sizes[index % len(sizes)], [master_seed, f, index]
            parents = [r for rs in pool.values() for r in rs if r["class"] == "regular" and r["n"] == n]
            pos, params, parent = draw(family, np.random.default_rng(seed), n, parents)
            pool[family].append(make_record(family, index, seed, pos, params, parent))
    return [r for rs in pool.values() for r in rs]


def quotas():
    """{(family, split, role): count}. Halves are rounded so that every split gets 100 + 100."""
    out, flip_split, flip_role = {}, 0, [0, 0]
    for cls, total in CLASS_TOTALS.items():
        names = [f for f, (c, _) in FAMILIES.items() if c == cls]
        for k, family in enumerate(names):
            count = total // len(names) + (k < total % len(names))
            half = [count // 2, count // 2]
            if count % 2:
                half[flip_split] += 1
                flip_split ^= 1
            for s, split in enumerate(SPLITS):
                role = [half[s] // 2, half[s] // 2]
                if half[s] % 2:
                    role[flip_role[s]] += 1
                    flip_role[s] ^= 1
                out[family, split, "source"], out[family, split, "target"] = role
    return out


def _bin(values):
    span = np.ptp(values)
    return np.minimum((BINS * (values - values.min()) / (span or 1)).astype(int), BINS - 1)


def select(pool, master_seed):
    """Greedy choice of the emptiest grid cell, never creating a leak between the splits."""
    rng = np.random.default_rng([master_seed, 999])
    n = np.array([r["n"] for r in pool])
    family = np.array([r["family"] for r in pool])
    root = np.array([r["parent"] or r["id"] for r in pool])
    env = [Environments(np.array(r["positions"])) for r in pool]
    profile = np.array([e.profile for e in env])
    deg, std = np.zeros(len(pool), int), np.zeros(len(pool), int)
    for f in FAMILIES:
        m = family == f
        deg[m] = _bin(np.array([r["mean_degree"] for r in pool])[m])
        std[m] = _bin(np.array([r["std_degree"] for r in pool])[m])

    split_of = np.full(len(pool), -1)
    blocked = np.zeros((len(pool), 2), bool)     # blocked[i, s]: i may not enter split s
    chosen, todo = [], quotas()
    while any(todo.values()):
        for (f, split, role), left in list(todo.items()):
            if not left:
                continue
            s = SPLITS.index(split)
            free = np.flatnonzero((family == f) & np.isin(n, ROLE_SIZES[role])
                                  & (split_of < 0) & ~blocked[:, s])
            if not len(free):
                raise RuntimeError(f"no candidate left for {f}, {split}, {role}")
            mine = np.flatnonzero((family == f) & (split_of == s))
            key = [(np.sum(n[mine] == n[i]),
                    np.sum((deg[mine] == deg[i]) & (std[mine] == std[i])),
                    np.sum(deg[mine] == deg[i]), np.sum(std[mine] == std[i]),
                    rng.random()) for i in free]
            i = free[min(range(len(free)), key=key.__getitem__)]
            split_of[i] = s
            chosen.append({**pool[i], "split": split, "role": role})
            todo[f, split, role] -= 1
            blocked[root == root[i], 1 - s] = True
            for j in np.flatnonzero((abs(profile - profile[i]).sum(1) < LEAK_D0) & ~blocked[:, 1 - s]):
                if env_distance(env[i], env[j]) < LEAK_D0:
                    blocked[j, 1 - s] = True
    order = {r["id"]: k for k, r in enumerate(pool)}
    return sorted(chosen, key=lambda r: order[r["id"]])


def check_with_pulser(records):
    """Raises if AnalogDevice rejects an array."""
    from pulser import AnalogDevice, Register
    for r in records:
        AnalogDevice.validate_register(Register.from_coordinates(r["positions_um"], center=False, prefix="q"))


def save(records, path):
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]
