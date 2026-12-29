"""Two illustrations from the calibration split:

  figures/interactions.{pdf,png}      arrays with the exact interaction of every pair of atoms
  figures/transport_plans.{pdf,png}   how environment transport and GW match two arrays
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from shapely import MultiPoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import load  # noqa: E402
from atomarrays.geometry import distances  # noqa: E402
from atomarrays.transport import GW_STARTS, Array, _best, _random_plans, atom_costs  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "custom",
                     "mathtext.it": "Times New Roman:italic", "mathtext.rm": "Times New Roman",
                     "mathtext.bf": "Times New Roman:bold", "pdf.fonttype": 42, "font.size": 20})
INK = "#222222"
BLUES = LinearSegmentedColormap.from_list("b", ["#dbe8f7", "#2F6DB5", "#0d2f5c"])
GREENS = LinearSegmentedColormap.from_list("g", ["#d9f0e2", "#2E8B57", "#0b3d22"])
COST = LinearSegmentedColormap.from_list("c", ["#9a9a9a", "#e0913f", "#b3261e"])
RECORDS = {r["id"]: r for r in load(ROOT / "data" / "arrays.jsonl")}


def upright(pos, turn=0.0):
    """Long side horizontal, then turned."""
    c = np.array(MultiPoint(pos).buffer(1e-3).minimum_rotated_rectangle.exterior.coords)
    sides = np.diff(c[:3], axis=0)
    u = sides[np.linalg.norm(sides, axis=1).argmax()]
    t = np.arctan2(u[1], u[0]) - turn
    p = pos @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return p - (p.max(0) + p.min(0)) / 2


def name_of(r, atoms=True):
    label = r["family"].replace("sparse_", "sparse ").replace("_", " ").replace("lieb", "Lieb")
    return f"{label} ({r['n']} atoms)" if atoms else f"{label} ({r['n']})"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"{name}.{ext}", dpi=170, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def interactions(ids):
    norm = PowerNorm(0.4, 0.005, 9)
    fig, axes = plt.subplots(1, len(ids), figsize=(17, 4.7), gridspec_kw={"wspace": 0.03})
    for ax, i in zip(axes, ids):
        r = RECORDS[i]
        pos = upright(np.array(r["positions"]))
        d = distances(pos)
        pairs = sorted(((x, y) for y in range(len(pos)) for x in range(y)), key=lambda p: -d[p])
        labels = list(pos)
        for x, y in pairs:
            v = d[x, y] ** -6
            if v < 0.005:
                continue
            # A slight bow keeps lines that pass over a third atom visible.
            a, b = pos[x], pos[y]
            u = (b - a) / d[x, y]
            t = np.linspace(0, 1, 30)[:, None]
            on_line = any(k not in (x, y) and 0 < (pos[k] - a) @ u < d[x, y]
                          and abs(np.cross(np.r_[u, 0], np.r_[pos[k] - a, 0])[2]) < 0.12 for k in range(len(pos)))
            bow = 0.13 * d[x, y] * 4 * t * (1 - t) * np.array([-u[1], u[0]]) if on_line else 0
            line = a + t * (b - a) + bow
            ax.plot(*line.T, color=BLUES(norm(v)), lw=1 + 5.5 * v / (1 + v), zorder=1 + v / 100,
                    solid_capstyle="round")
            if d[x, y] <= 1.3:
                spot = max((line[k] + 0 for k in (15, 12, 18, 9, 21, 7, 23)),
                           key=lambda q: min(0.33, *(np.linalg.norm(q - o) for o in labels)))
                labels.append(spot)
                ax.text(*spot, f"{v:.2f}" if v < 0.995 else f"{v:.1f}", fontsize=18, ha="center", va="center",
                        color=INK, zorder=4, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.9))
        ax.scatter(*pos.T, s=330, color="#C8691C", edgecolor="white", lw=1.5, zorder=5)
        ax.set_title(name_of(r), fontsize=23, pad=3)
        half = np.abs(pos).max(0) + 0.28
        side = max(half[0], half[1] * 17 / len(ids) / 4.1)
        ax.set(xlim=(-side, side), ylim=(-side * 4.1 * len(ids) / 17, side * 4.1 * len(ids) / 17), aspect="equal")
        ax.axis("off")
        lo = ax.get_ylim()[0]
        ax.plot([-side + 0.1, -side + 1.1], [lo + 0.08] * 2, color=INK, lw=3, solid_capstyle="butt")
        ax.text(-side + 1.17, lo + 0.08, "$R_b$", fontsize=20, va="center")
    bar = fig.colorbar(ScalarMappable(norm, BLUES), ax=axes, fraction=0.016, pad=0.008,
                       ticks=[0.01, 0.1, 0.5, 1, 3, 8])
    bar.ax.set_yticklabels(["0.01", "0.1", "0.5", "1", "3", "8"])
    bar.set_label(r"interaction $V_{ij}=(R_b/r_{ij})^6$", fontsize=21)
    save(fig, "interactions")


def plans(pairs):
    fig, axes = plt.subplots(2, len(pairs), figsize=(17, 8.2), gridspec_kw={"wspace": 0.05, "hspace": 0.13})
    arrays = {i: Array(RECORDS[i]["positions"]) for p in pairs for i in p}
    shade = Normalize(0, max(a.degree.max() for a in arrays.values()))
    heat = Normalize(0, 3)
    losses = {}
    for t in (1, 2):
        for p in load(ROOT / "data" / "stage3" / f"outcomes_{t}pi.jsonl"):
            if p["split"] == "calibration":
                losses[p["source"], p["target"], t] = p["loss"]
    for col, (s, t) in enumerate(pairs):
        a, b = arrays[s], arrays[t]
        cost = atom_costs(a.env[6], b.env[6])
        env_plan = ot.emd(a.p, b.p, cost)
        solve = lambda g: ot.gromov.gromov_wasserstein2(a.K, b.K, a.p, b.p, "square_loss", G0=g, log=True)  # noqa: E731,B023
        gw, gw_plan = _best(solve, [env_plan, np.outer(a.p, b.p),
                                    *_random_plans(a, b, GW_STARTS - 2, np.random.default_rng(0))])
        # Source on the left, target on the right, long sides vertical
        pa, pb = (upright(np.array(RECORDS[k]["positions"]), np.pi / 2) for k in (s, t))
        left, right = pa - [pa[:, 0].max() + 0.8, 0], pb - [pb[:, 0].min() - 0.8, 0]
        for row, plan in enumerate((env_plan, gw_plan)):
            ax = axes[row, col]
            for x, y in zip(*np.nonzero(plan > 1e-6)):
                ax.plot(*np.array([left[x], right[y]]).T, color=COST(heat(cost[x, y])),
                        lw=0.6 + 45 * plan[x, y], alpha=0.85, zorder=1, solid_capstyle="round")
            for pos, arr, tint in ((left, a, BLUES), (right, b, GREENS)):
                d = distances(pos)
                for i in range(arr.n):
                    for j in range(i):
                        if d[i, j] <= 1:
                            ax.plot(*pos[[i, j]].T, color=INK, lw=2.2, zorder=2)
                ax.scatter(*pos.T, c=arr.degree, cmap=tint, norm=shade, s=230, edgecolor=INK, lw=1.2, zorder=3)
            moved = float((plan * cost).sum())
            text = (rf"$D_0$ = {moved:.2f}" if row == 0 else f"GW = {gw:.3f}   (plan cost {moved:.2f})")
            if row == 0:
                ax.set_title(f"{name_of(RECORDS[s], False)}  $\\rightarrow$ {name_of(RECORDS[t], False)}\n"
                             f"loss {100 * losses[s, t, 1]:.1f}% ($\\pi$), {100 * losses[s, t, 2]:.1f}% (2$\\pi$)",
                             fontsize=19, pad=4, linespacing=1.05)
            ax.text(0.5, -0.005, text, transform=ax.transAxes, ha="center", va="top", fontsize=21)
            both = np.vstack([left, right])
            # Fill the panel, so that titles and captions line up across columns
            lo, hi = both.min(0) - 0.22, both.max(0) + 0.22
            box = ax.get_window_extent()
            size = np.maximum(hi - lo, (hi - lo)[::-1] * [box.width / box.height, box.height / box.width])
            mid = (lo + hi) / 2
            ax.set(xlim=(mid[0] - size[0] / 2, mid[0] + size[0] / 2),
                   ylim=(mid[1] - size[1] / 2, mid[1] + size[1] / 2), aspect="equal")
            ax.axis("off")
        print(s, "->", t, "D0 atoms", round(float((env_plan * cost).sum()), 3), "GW", round(gw, 4))
    for row, label in enumerate(("environment transport", "Gromov–Wasserstein")):
        axes[row, 0].text(-0.03, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, ha="right", va="center",
                          fontsize=23, weight="bold")
    # Source and target differ in hue; darkness is the degree in both
    for x, cmap, side in ((0.915, BLUES, "source"), (0.931, GREENS, "target")):
        bar = fig.colorbar(ScalarMappable(shade, cmap), cax=fig.add_axes([x, 0.53, 0.012, 0.27]))
        bar.ax.text(0.5, 1.03, side, transform=bar.ax.transAxes, rotation=90, ha="center", va="bottom", fontsize=20)
        if side == "source":
            bar.set_ticks([])
    bar.set_label("degree of the atom", fontsize=21)
    fig.colorbar(ScalarMappable(heat, COST), cax=fig.add_axes([0.915, 0.1, 0.012, 0.34]),
                 extend="max").set_label("cost of a match $c$", fontsize=21)
    save(fig, "transport_plans")


if __name__ == "__main__":
    interactions(["square-065", "random-006", "mixed_groups-040"])
    plans([("lieb-036", "ring-037"), ("mixed_groups-025", "mixed_groups-067"),
           ("triangles-112", "displaced_lattice-046")])
