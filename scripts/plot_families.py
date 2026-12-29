"""Draw several kept arrays of every family: figures/families.pdf and .png.

Arrays in a row share one scale. They are packed into each panel by raster search;
rotating an array does not change its physics, so they are turned to fit.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection, LineCollection
from scipy.signal import fftconvolve
from shapely import MultiPoint, affinity, contains_xy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import load  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "custom",
                     "mathtext.it": "Times New Roman:italic", "mathtext.rm": "Times New Roman",
                     "pdf.fonttype": 42})
INK = "#222222"
# Rows of (class title, colour, [(family, label, panel width in Rb)]); height in Rb.
ROWS = [
    (11.4, [("Lines", "#2F6DB5", [("chain", "chain", 4.9), ("ring", "ring", 5.0),
                                  ("ladder", "ladder", 5.0),
                                  ("triangular_ladder", "triangular ladder", 7.0)]),
            ("Regular lattices", "#C8691C", [("square", "square", 5.6), ("triangular", "triangular", 5.6),
                                             ("honeycomb", "honeycomb", 6.0), ("kagome", "kagome", 5.6),
                                             ("lieb", "Lieb", 5.6)])]),
    (13.6, [("Irregular", "#2E8B57", [("random_filling", "random filling", 7.9),
                                      ("displaced_lattice", "displaced lattice", 8.4),
                                      ("random", "random", 7.0)]),
            ("Clustered", "#B0417E", [("pairs", "pairs", 7.2), ("triangles", "triangles", 7.2),
                                      ("mixed_groups", "mixed groups", 7.6)]),
            ("Sparse", "#7A5AC8", [("sparse_lattice", "lattice", 7.6), ("sparse_random", "random", 7.6)])]),
]
WIDTH = 16.0                       # inches
FONT, TITLE = 22, 26
PAD, GAP, STEP = 0.36, 0.14, 0.1   # halo around atoms, space between halos, raster (Rb)
TRIES = 2000


def orientations(pos):
    """Rotations that align the bounding rectangle with the axes, with halo masks."""
    c = np.array(MultiPoint(pos).buffer(1e-3).minimum_rotated_rectangle.exterior.coords)
    side = c[1] - c[0]
    out = []
    for quarter in (0, np.pi / 2):
        t = quarter - np.arctan2(side[1], side[0])
        p = pos @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        p = p - p.min(0) + PAD
        halo = MultiPoint(p).convex_hull.buffer(PAD)
        w, h = p.max(0) + PAD
        x, y = np.meshgrid(np.arange(-GAP, w + GAP + STEP, STEP), np.arange(-GAP, h + GAP + STEP, STEP))
        out.append((p, halo, contains_xy(halo.buffer(GAP), x, y)))
    return out


def pack(records, width, height, rng):
    """Best of many random bottom-left packings: most area covered, then most sizes shown."""
    shapes = [orientations(np.array(r["positions"])) for r in records]
    grid = (int((height + 2 * GAP) / STEP), int((width + 2 * GAP) / STEP))
    best, best_score = [], -1
    for _ in range(TRIES):
        used, placed, area = np.zeros(grid), [], 0
        misses = 0
        for i in rng.permutation(len(records)):
            for p, halo, mask in (shapes[i][k] for k in rng.permutation(2)):
                if mask.shape[0] > grid[0] or mask.shape[1] > grid[1]:
                    continue
                hit = fftconvolve(used, mask[::-1, ::-1].astype(float), mode="valid")
                free = np.argwhere(hit < 0.5)
                if len(free):
                    y, x = free[0]
                    used[y:y + mask.shape[0], x:x + mask.shape[1]] += mask
                    placed.append((p + [x * STEP, y * STEP], affinity.translate(halo, x * STEP, y * STEP),
                                   records[i]))
                    area += halo.area
                    break
            else:
                misses += 1
                if misses > 5:
                    break
        score = area / (width * height) + 0.02 * len({r["n"] for *_, r in placed})
        if score > best_score:
            best, best_score = placed, score
    return best


def main():
    records = load(ROOT / "data" / "arrays.jsonl")
    rng = np.random.default_rng(0)
    head, name, sep = 0.44, 0.38, 0.06             # inches: class title, family name, gaps
    scales = [WIDTH / sum(w for _, _, fs in row for *_, w in fs) for _, row in ROWS]
    total = sum(h * s + head + name + sep for (h, _), s in zip(ROWS, scales))
    fig = plt.figure(figsize=(WIDTH, total))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, WIDTH), ylim=(0, total))
    ax.axis("off")
    top = total
    for (height, row), s in zip(ROWS, scales):
        x = 0.0
        floor = top - head - name - height * s
        for title, colour, families in row:
            x0 = x
            for family, label, width in families:
                w = width * s
                ax.text(x + w / 2, top - head - name / 2, label, fontsize=FONT, color=INK,
                        ha="center", va="center")
                mine = [r for r in records if r["family"] == family]
                placed = pack(mine, width - 0.2, height, rng)
                lo = np.min([h.bounds[:2] for _, h, _ in placed], 0)
                hi = np.max([h.bounds[2:] for _, h, _ in placed], 0)
                shift = (np.array([width, height]) - lo - hi) / 2
                for pos, halo, r in placed:
                    q = (pos + shift) * s + [x, floor]
                    hx, hy = np.array(halo.exterior.coords).T
                    ax.fill((hx + shift[0]) * s + x, (hy + shift[1]) * s + floor, color=colour,
                            alpha=0.13, lw=0)
                    ax.add_collection(LineCollection([q[e] for e in r["edges"]], colors="#555555", lw=1.6, zorder=2))
                    d = np.full(len(q), 0.40 * s)
                    ax.add_collection(EllipseCollection(d, d, 0 * d, units="xy", offsets=q, zorder=3,
                                                        transOffset=ax.transData, facecolors=colour,
                                                        edgecolors="white", linewidths=0.7))
                print(f"{family}: {len(placed)} arrays, sizes {sorted(r['n'] for *_, r in placed)}")
                x += w
            ax.plot([x0 + 0.06, x - 0.06], [top - head + 0.01] * 2, color=colour, lw=2.5)
            ax.text((x0 + x) / 2, top - head / 2 + 0.02, title, fontsize=TITLE, weight="bold", color=INK,
                    ha="center", va="center")
        # Scale bar of one blockade radius at the left end of the header line.
        y = top - head / 2 + 0.02
        ax.plot([0.12, 0.12 + s], [y, y], color=INK, lw=2.5, solid_capstyle="butt")
        for xx in (0.12, 0.12 + s):
            ax.plot([xx, xx], [y - 0.07, y + 0.07], color=INK, lw=2)
        ax.text(0.2 + s, y, "$R_b$", fontsize=FONT, color=INK, ha="left", va="center")
        top = floor - sep
    for path in ("figures/families.png", "figures/families.pdf"):
        (ROOT / path).parent.mkdir(exist_ok=True)
        fig.savefig(ROOT / path, dpi=200, bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    main()
