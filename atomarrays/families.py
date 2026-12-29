"""The 17 families of geometry (proposal, Fig. "Families of geometry" and Table "The 400 arrays").

Each family is a function (rng, n) -> (positions, params), or None if the draw is
unusable. `draw` retries until a draw satisfies the class rules.
"""
import numpy as np

from .geometry import MAX_GAP, MAX_RADIUS, fits_device, is_connected

SIZES = (6, 8, 10, 12, 14)
SPACING = (0.70, 0.98)
CLUSTER_SPACING = (0.70, 0.90)
CLUSTER_GAP = (1.10, 1.60)
SPARSE_SPACING = (1.00, 1.45)
FILLING = (0.50, 0.75)
DISPLACEMENT = (0.04, 0.12)

_H = np.sqrt(3) / 2
# lattice name -> (primitive vectors, basis), nearest-neighbour distance 1
LATTICES = {
    "square": ([[1, 0], [0, 1]], [[0, 0]]),
    "triangular": ([[1, 0], [0.5, _H]], [[0, 0]]),
    "honeycomb": ([[2 * _H, 0], [_H, 1.5]], [[0, 0], [0, 1]]),
    "kagome": ([[2, 0], [1, 2 * _H]], [[0, 0], [1, 0], [0.5, _H]]),
    "lieb": ([[2, 0], [0, 2]], [[0, 0], [1, 0], [0, 1]]),
}


# ---------------------------------------------------------------- lines
def chain(rng, n):
    # A straight chain must fit in the field: 14 atoms stop at 0.81 Rb.
    top = SPACING[1] if n > 14 else min(SPACING[1], 2 * MAX_RADIUS / (n - 1))
    a = rng.uniform(SPACING[0], top)
    return np.c_[a * np.arange(n), np.zeros(n)], {"spacing": a}


def ring(rng, n):
    a = rng.uniform(*SPACING)
    t = 2 * np.pi * np.arange(n) / n
    return a / (2 * np.sin(np.pi / n)) * np.c_[np.cos(t), np.sin(t)], {"spacing": a}


def ladder(rng, n):
    a, h = rng.uniform(*SPACING, size=2)
    x, y = np.divmod(np.arange(n), 2)
    return np.c_[a * x, h * y], {"spacing": a, "rung_height": h}


def triangular_ladder(rng, n):
    a, rung = rng.uniform(*SPACING, size=2)
    h = np.sqrt(rung**2 - a**2 / 4)       # rung = length of the slanted bond
    k = np.arange(n)
    return np.c_[a * k / 2, h * (k % 2)], {"spacing": a, "rung_length": rung, "rung_height": h}


# ---------------------------------------------------------------- lattices
def cut_patch(rng, n, lattice):
    """n sites nearest to a random point, in a randomly stretched metric."""
    vectors, basis = (np.array(v, float) for v in LATTICES[lattice])
    ij = np.stack(np.meshgrid(np.arange(-7, 8), np.arange(-7, 8)), -1).reshape(-1, 2)
    sites = (ij @ vectors)[:, None] + basis[None]
    d = sites.reshape(-1, 2) - rng.uniform(size=2) @ vectors
    t, stretch = rng.uniform(0, np.pi), rng.uniform(1, 2)
    u = d @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    patch = d[np.argsort(np.hypot(u[:, 0], stretch * u[:, 1]))[:n]]
    return patch if is_connected(patch, 1.0) else None


def _bulk(lattice):
    def family(rng, n):
        a = rng.uniform(*SPACING)
        patch = cut_patch(rng, n, lattice)
        return None if patch is None else (a * patch, {"spacing": a, "lattice": lattice})
    return family


# ---------------------------------------------------------------- irregular
def random_filling(rng, n):
    # Large sparse fillings hold together only through diagonals of at most 1.2 Rb.
    a = rng.uniform(SPACING[0], SPACING[1] if n <= 14 else MAX_GAP / np.sqrt(2))
    grids = [(w, h) for w in range(2, 7 if n <= 14 else 12) for h in range(w, 2 * w + 1)
             if FILLING[0] <= n / (w * h) <= FILLING[1]]
    w, h = grids[rng.integers(len(grids))]
    sites = a * np.array([(x, y) for x in range(w) for y in range(h)], float)
    for _ in range(5000):
        pos = sites[np.sort(rng.choice(w * h, n, replace=False))]
        if is_connected(pos, MAX_GAP):
            return pos, {"spacing": a, "grid": [w, h], "filling": n / (w * h)}
    return None


def displaced_lattice(rng, parent):
    """Every atom of a parent patch moves by the same length in a random direction."""
    base = np.array(parent["positions"])
    delta = rng.uniform(*DISPLACEMENT)
    for _ in range(200):
        t = rng.uniform(0, 2 * np.pi, len(base))
        pos = base + delta * np.c_[np.cos(t), np.sin(t)]
        if fits_device(pos - pos.mean(0)) and is_connected(pos, MAX_GAP):
            return pos, {"spacing": parent["params"]["spacing"],
                         "lattice": parent["params"]["lattice"], "displacement": delta}
    return None


def _grow(rng, n, dmin, reach):
    """Add atoms one by one, each within `reach` of a placed atom and >= dmin from all."""
    pos = [np.zeros(2)]
    for _ in range(20000):
        if len(pos) == n:
            return np.array(pos)
        t, r = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(dmin**2, reach**2))
        p = pos[rng.integers(len(pos))] + r * np.array([np.cos(t), np.sin(t)])
        if np.linalg.norm(np.array(pos) - p, axis=1).min() >= dmin:
            pos.append(p)
    return None


def random_min_distance(rng, n):
    d = rng.uniform(*SPACING)
    pos = _grow(rng, n, d, MAX_GAP)
    return None if pos is None else (pos, {"min_distance": d})


# ---------------------------------------------------------------- clustered
_MOTIFS = {
    2: np.array([[-0.5, 0], [0.5, 0]]),
    3: np.array([[0, 1], [-_H, -0.5], [_H, -0.5]]) / np.sqrt(3),
    4: np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]),
}


def _place_groups(rng, sizes, a, gap):
    """Each new group sits exactly `gap` from the nearest earlier group."""
    pos = np.zeros((0, 2))
    for size in sizes:
        options = []
        for _ in range(12):
            t, phi = rng.uniform(0, 2 * np.pi, 2)
            rot = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
            group = a * _MOTIFS[size] @ rot
            if len(pos) == 0:
                options = [group]
                break
            # Slide in from far away along phi until the first contact at `gap`.
            u = np.array([np.cos(phi), np.sin(phi)])
            diff = (pos[:, None] - group[None]).reshape(-1, 2)
            along = diff @ u
            free = gap**2 - (diff**2).sum(1) + along**2
            s = (along + np.sqrt(np.maximum(free, 0)))[free >= 0].max()
            options.append(group + s * u)
        centre = pos.mean(0) if len(pos) else np.zeros(2)
        # Keep one of the more compact placements so large arrays fit the field.
        options.sort(key=lambda g: np.linalg.norm(g.mean(0) - centre))
        pos = np.vstack([pos, options[rng.integers(min(4, len(options)))]])
    return pos


def _clustered(split):
    def family(rng, n):
        sizes = split(rng, n)
        a, gap = rng.uniform(*CLUSTER_SPACING), rng.uniform(*CLUSTER_GAP)
        return (_place_groups(rng, sizes, a, gap),
                {"spacing": a, "gap": gap, "groups": [int(s) for s in sizes]})
    return family


def _mixed_sizes(rng, n):
    while True:
        sizes = []
        while sum(sizes) < n:
            sizes.append(int(rng.integers(2, 5)))
        if sum(sizes) == n and len(set(sizes)) > 1:
            return sizes


# ---------------------------------------------------------------- sparse
def sparse_lattice(rng, n):
    a, lattice = rng.uniform(*SPARSE_SPACING), str(rng.choice(list(LATTICES)))
    patch = cut_patch(rng, n, lattice)
    return None if patch is None else (a * patch, {"spacing": a, "lattice": lattice})


def sparse_random(rng, n):
    # Every nearest-neighbour distance lies between d and the top of the range.
    d = rng.uniform(SPARSE_SPACING[0], SPARSE_SPACING[1] - 0.05)
    pos = _grow(rng, n, d, SPARSE_SPACING[1])
    return None if pos is None else (pos, {"min_distance": d})


# name -> (class, function). displaced_lattice takes a parent array instead of a size.
FAMILIES = {
    "chain": ("lines", chain),
    "ring": ("lines", ring),
    "ladder": ("lines", ladder),
    "triangular_ladder": ("lines", triangular_ladder),
    "square": ("regular", _bulk("square")),
    "triangular": ("regular", _bulk("triangular")),
    "honeycomb": ("regular", _bulk("honeycomb")),
    "kagome": ("regular", _bulk("kagome")),
    "lieb": ("regular", _bulk("lieb")),
    "random_filling": ("irregular", random_filling),
    "displaced_lattice": ("irregular", displaced_lattice),
    "random": ("irregular", random_min_distance),
    "pairs": ("clustered", _clustered(lambda rng, n: [2] * (n // 2))),
    "triangles": ("clustered", _clustered(lambda rng, n: [3] * (n // 3))),
    "mixed_groups": ("clustered", _clustered(_mixed_sizes)),
    "sparse_lattice": ("sparse", sparse_lattice),
    "sparse_random": ("sparse", sparse_random),
}
CONNECTED_CLASSES = ("lines", "regular", "irregular")


def sizes_of(family):
    return (6, 12) if family == "triangles" else SIZES   # only multiples of 3


def is_valid(pos, cls):
    return fits_device(pos) and (cls not in CONNECTED_CLASSES or is_connected(pos, MAX_GAP))


def draw(family, rng, n, parents=()):
    """One valid array, centred on its centroid. Returns (positions, params, parent id)."""
    cls, make = FAMILIES[family]
    for _ in range(2000):
        parent = parents[rng.integers(len(parents))] if family == "displaced_lattice" else None
        out = make(rng, n if parent is None else parent)
        if out is None:
            continue
        pos = np.round(out[0] - out[0].mean(0), 9)
        if is_valid(pos, cls):
            return pos, out[1], parent and parent["id"]
    raise RuntimeError(f"no valid {family} array with {n} atoms")
