"""Result figures (PNG) and tables of short_paper/, read from short_paper/results. Run collect_results.py first.

Writes short_paper/figures/*.png, short_paper/tables/*.tex, and short_paper/results/plotted/*.csv with the plotted values.
No result is typed in this file.
"""
import csv
import json
import logging
import sys
from itertools import permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager  # noqa: E402
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
import numpy as np
import ot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import load  # noqa: E402
from atomarrays.envdist import env_costs, env_distance  # noqa: E402
from atomarrays.geometry import RB_UM, distances, interaction  # noqa: E402
from atomarrays.transport import Array, atom_costs  # noqa: E402

PAPER = ROOT / "short_paper"
RES = PAPER / "results"
FONT = next((f for f in ("Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral")
             if f in {x.name for x in matplotlib.font_manager.fontManager.ttflist}), "STIXGeneral")     # same metrics on Linux
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
WIDE = 3.5                                                           # width of an IEEE column, inches
plt.rcParams.update({"font.family": FONT, "mathtext.fontset": "custom", "mathtext.it": f"{FONT}:italic",
                     "mathtext.rm": FONT, "mathtext.bf": f"{FONT}:bold", "font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": .6,
                     "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.labelpad": 2, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.titlepad": 4,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 4,
                     "legend.frameon": False, "legend.handlelength": 1.7, "legend.columnspacing": 1.1, "legend.handletextpad": .4})
INK, BLUE, ORANGE, GREEN, PLUM = "#333333", "#2F6DB5", "#C8691C", "#2E8B57", "#7A4E9E"
NAME = {"D0": "Environments $D_0$", "w1_degree": "$W_1$ of degrees", "two_numbers": "Two numbers", "GW": "GW", "FGW_0.5": "FGW", "fixed": "Fixed list"}
LOOK = {"D0": (ORANGE, "o"), "w1_degree": (BLUE, "s"), "two_numbers": (GREEN, "^"), "fixed": (PLUM, "D"), "FGW_0.5": ("#8C564B", "x")}
PI = {1: r"$\pi$", 2: r"$2\pi$", 3: r"$3\pi$"}
OMEGA = r"$\Omega_{\mathrm{max}}T=$"


def raw(name):
    return json.loads((RES / "raw" / name).read_text())


TEST, NEW, LARGE = (raw(p) for p in ("3_choice/results_test.json", "4_further_targets/results.json", "3_choice/large_calibration.json"))
RANK, REAL = raw("2_ranking/results_test.json"), raw("5_measured_data/results_locked.json")
REACH = raw("5_measured_data/reach_check.json")
FGW = raw("3_choice_fgw/results.json")                              # fused GW, added after the test


def values(name, head, rows):
    (RES / "plotted").mkdir(exist_ok=True)
    with open(RES / "plotted" / f"{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([head, *rows])


def save(fig, name):
    (PAPER / "figures").mkdir(exist_ok=True)
    fig.savefig(PAPER / "figures" / f"{name}.png", dpi=600)
    plt.close(fig)


def summary(which, t, k, s):
    """(mean loss, share served, [difference to D0, low, high]) of the best of the first k pulses."""
    if s == "FGW_0.5":
        x = FGW[which][f"{t}pi"][f"best of {k}"][s]
        return x["mean_loss"], x["served"], x["extra_loss_vs_D0"]
    if which == "test":
        x = TEST[f"{t}pi"]["short list"][f"{k}, 0.05"][s]
        return x["mean_loss"], x["served"], x["extra_loss_vs_D0"]
    x = NEW[f"{t}pi"][f"best of {k}"][s]
    return x["mean_loss"], x["served_5"], x["extra_loss_vs_D0"]


# ------------------------------------------------------------------ figures
def turn(pos):
    """Long side horizontal."""
    p = pos - pos.mean(0)
    a = min(np.linspace(0, np.pi, 181), key=lambda a: np.ptp(p @ [-np.sin(a), np.cos(a)]))
    p = p @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return p - (p.max(0) + p.min(0)) / 2


def task(target="honeycomb-099", ranks=(1, 50, 100), t=2):
    """One test target and the sources at fixed ranks by D0. The target is an example chosen for a clear picture."""
    with open(RES / "per_target" / "pairs_test.csv") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["target"] == target), key=lambda r: float(r["D0"]))
    pos = {r["id"]: np.array(r["positions"]) for r in load(RES / "raw" / "1_simulation" / "arrays.jsonl")}
    with open(RES / "per_target" / "pulses.csv") as f:
        pulses = {r["array"]: np.array([float(v) for k, v in r.items() if k.startswith(("Omega_", "Delta_"))]) for r in csv.DictReader(f) if r["duration"] == f"{t}pi"}
    top, head, row = .56, .17, .44                                   # inches: target band, column names, one row
    W, H = WIDE, top + head + row * len(ranks) + .02
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")

    def array(name, x, y, w, h, colour, size):
        """The array centred on (x, y), scaled into w by h, with lines between atoms within the blockade radius."""
        p, r = turn(pos[name]), distances(pos[name])
        s = min(w / np.ptp(p[:, 0]), h / max(np.ptp(p[:, 1]), 1e-9))
        q = p * s + [x, y]
        for a, b in zip(*np.nonzero(np.triu(r <= 1, 1))):
            ax.plot(*q[[a, b]].T, color=colour, alpha=.5, lw=1, zorder=1)
        ax.scatter(*q.T, s=size, color=colour, edgecolors="white", linewidths=.35, zorder=2)

    def family(name):
        return name.rsplit("-", 1)[0].replace("_", " ")

    say = lambda x, y, s, **k: ax.text(x, y, s, **({"va": "center", "ha": "center"} | k))  # noqa: E731
    ax.add_patch(plt.Rectangle((0, H - top), W, top, color="#EAF4EE", lw=0, zorder=0))
    array(target, .53, H - top / 2, .9, top - .1, GREEN, 23)
    say(1.11, H - top / 2, f"New array $B$: {family(target)}, {len(pos[target])} atoms, no pulse.\nWhich of the {len(rows)} stored pulses to use?", ha="left", linespacing=1.3)
    y = H - top - head / 2
    columns = (.17, .87, 1.9, 2.62, 3.18)
    for x, s in zip(columns, ("Rank", "Stored array $A$", "Its pulse", "$D_0(A,B)$", "Loss on $B$")):
        say(x, y, s)
    ax.plot([0, W], [H - top - head] * 2, color=INK, lw=.6)
    out = []
    for i, rank in enumerate(ranks):
        r = rows[rank - 1]
        pulse, loss = pulses[r["source"]], float(r[f"loss_{t}pi"])
        mid = H - top - head - row * (i + .5)
        if i:
            ax.plot([0, W], [mid + row / 2] * 2, color="#DDDDDD", lw=.5)
        array(r["source"], columns[1], mid + .045, .84, row - .16, BLUE, 13)
        say(columns[1], mid - row / 2 + .048, family(r["source"]), fontsize=6.5, color="#555555")
        x0, w, y0, h = columns[2] - .34, .68, mid - .17, .34
        x = x0 + w * np.linspace(0, 1, 6)
        ax.fill_between(x, y0, y0 + h * np.r_[0, pulse[:4], 0], color=BLUE, alpha=.2, lw=0)
        ax.plot(x, y0 + h * np.r_[0, pulse[:4], 0], color=BLUE, lw=1)
        ax.plot(x0 + w * np.linspace(0, 1, 5), y0 + h * (.5 + pulse[4:] / 8), color=ORANGE, lw=1.1)
        for a, s in ((columns[0], str(rank)), (columns[3], f"{float(r['D0']):.2f}"), (columns[4], f"{100 * loss:.1f}%")):
            say(a, mid, s)
        out.append([target, rank, r["source"], r["D0"], loss, *pulse])
    save(fig, "task")
    values("fig1_task", ["target", "rank by D0", "source", "D0", "loss at 2pi", *(f"Omega_{k}" for k in range(1, 5)), *(f"Delta_{k}" for k in range(1, 6))], out)


def matching(a, b):
    """Best matching of two environments with the centre fixed, by trying all of them."""
    best = (np.inf, None)
    for q in permutations(range(1, len(a))):
        c = b[np.ix_((0, *q), (0, *q))]
        w = np.maximum(np.maximum.outer(a[0], a[0]), np.maximum.outer(c[0], c[0]))
        best = min(best, (np.triu(w * abs(a - c), 1).sum(), q), key=lambda x: x[0])
    order = (0, *best[1])
    return best[0], b[np.ix_(order, order)], order


def lay(target, stored, problem):
    """Turn, mirror and shift the stored array so that as much mass as possible moves straight down, as on the project page.

    This changes no distance. Of the plans with the same least cost, the straightest is taken. problem is
    (masses, masses, costs, atom of each node, atom of each node). Returns the placed positions and the plan between atoms.
    """
    p, q, C, atom_a, atom_b = problem
    n, m = len(stored), len(target)

    def solve(pos):
        off = np.linalg.norm(pos[:, None] - target[None], axis=2)             # sideways distance, stored x target
        straight = np.exp(-(off / .12) ** 2)
        plan = ot.emd(p, q, C + 1e-6 * (1 - straight[np.ix_(atom_a, atom_b)] + .002 * off[np.ix_(atom_a, atom_b)] ** 2))
        P = np.zeros((n, m))
        np.add.at(P, np.ix_(atom_a, atom_b), plan)
        return (P * (straight - .02 * off)).sum(), plan, P, straight

    def bonds(pos):
        return [(i, j) for i, j in zip(*np.nonzero(distances(pos) <= 1)) if i != j]

    best = None
    for mirror in (1, -1):
        flipped = stored * [1, mirror]
        for i, k in bonds(flipped):
            for j, l in bonds(target):
                u, v = flipped[k] - flipped[i], target[l] - target[j]
                a = np.arctan2(v[1], v[0]) - np.arctan2(u[1], u[0])
                pos = (flipped - flipped[i]) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + target[j]
                score = solve(pos)[0]
                if best is None or score > best[0] + 1e-9:
                    best = (score, pos)
    pos = best[1]
    for _ in range(6):                                                        # refine: best turn and shift for the upright links
        score, _, P, straight = solve(pos)
        W = P * straight
        ca, cb = W.sum(1) @ pos / W.sum(), W.sum(0) @ target / W.sum()
        U, _, Vt = np.linalg.svd((pos - ca).T @ W @ (target - cb))
        if np.linalg.det(U @ Vt) < 0:
            U[:, -1] *= -1
        moved = (pos - ca) @ U @ Vt + cb
        if solve(moved)[0] <= score + 1e-9:
            break
        pos = moved
    return pos, solve(pos)[1]


def transport(source="honeycomb-046", target="honeycomb-119"):
    """Everything is computed here from the positions, and D0 is compared with the stored value."""
    rec = {r["id"]: r for r in load(RES / "raw" / "1_simulation" / "arrays.jsonl")}
    pA, pB = (np.array(rec[i]["positions"]) for i in (source, target))
    A, B = Array(pA), Array(pB)
    EA, EB = A.env[6], B.env[6]

    # Nodes of the transport problem: an atom with one of its environments (several if atoms tie for the last place).
    (ia, ka), (ib, kb) = np.nonzero(EA.share), np.nonzero(EB.share)
    cost = env_costs(EA.k, EB.k)
    p, q = EA.share[ia, ka] / A.n, EB.share[ib, kb] / B.n
    pA, plan = lay(pB, pA, (p, q, cost[np.ix_(ka, kb)], ia, ib))
    P, PC = np.zeros((A.n, B.n)), np.zeros((A.n, B.n))
    np.add.at(P, np.ix_(ia, ib), plan)
    np.add.at(PC, np.ix_(ia, ib), plan * cost[np.ix_(ka, kb)])
    C = np.where(P > 1e-12, PC / np.maximum(P, 1e-12), atom_costs(EA, EB))     # mean cost of the mass moved, if any is
    d0 = float((C * P).sum())
    assert np.allclose(P.sum(1), 1 / A.n) and np.allclose(P.sum(0), 1 / B.n)
    with open(RES / "per_target" / "pairs_test.csv") as f:
        stored = next(float(r["D0"]) for r in csv.DictReader(f) if (r["source"], r["target"]) == (source, target))
    assert abs(d0 - stored) < 1e-6 and abs(d0 - env_distance(EA, EB)) < 1e-9
    unit = np.lcm(A.n, B.n)                                                    # 56 for 8 and 14 atoms

    # The pair of environments shown: the most similar one among the linked atoms that have a single environment.
    single = [np.flatnonzero((E.share > 0).sum(1) == 1) for E in (EA, EB)]
    i, j = min(((i, j) for i in single[0] for j in single[1] if P[i, j] > 1e-12), key=lambda x: (round(C[x], 9), -P[x]))
    near = []
    for pos, E, a in ((pA, EA, i), (pB, EB, j)):
        r, K = distances(pos), interaction(pos)
        others = np.delete(np.arange(len(pos)), a)
        members = np.r_[a, others[np.argsort(r[a, others], kind="stable")][:5]]
        k = int(np.argmax(E.share[a]))
        assert np.allclose(K[np.ix_(members, members)], E.k[k], atol=1e-6)
        near.append((members, E.k[k]))
    (mA, kA), (mB, kB) = near
    value, moved, order = matching(kA, kB)
    assert abs(value - C[i, j]) < 1e-9
    mB = mB[list(order)]

    W, H = 18.1, 7.2                                                           # cm; one axis, in cm
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    say = lambda x, y, s, **k: ax.text(x, y, s, **({"va": "center", "ha": "left"} | k))  # noqa: E731
    MARK = PLUM

    def heat(M, x, y, w, h, colour, fmt, top=1.0, rows=None, cols=None, size=6):
        rgb = np.array(matplotlib.colors.to_rgb(colour))
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                dark = .85 * min(M[a, b] / top, 1)
                ax.add_patch(plt.Rectangle((x + b * w, y - (a + 1) * h), w, h, color=tuple(1 - dark * (1 - rgb)), lw=0))
                say(x + (b + .5) * w, y - (a + .54) * h, fmt(M[a, b]), ha="center", fontsize=size, color="white" if dark > .55 else "black")
        ax.add_patch(plt.Rectangle((x, y - len(M) * h), M.shape[1] * w, len(M) * h, fill=False, ec="#777777", lw=.5))
        for a, name in enumerate(rows[0] if rows else ()):
            say(x - .14, y - (a + .54) * h, str(name), ha="center", fontsize=6, color=rows[1])
        for b, name in enumerate(cols[0] if cols else ()):
            say(x + (b + .5) * w, y + .13, str(name), ha="center", fontsize=6, color=cols[1])

    def box(x, y, w, h):
        ax.add_patch(plt.Rectangle((x, y - h), w, h, fill=False, ec=MARK, lw=1.4, zorder=6))

    # (a) the two arrays in two planes, seen as on the project page; lengths in micrometres
    yaw, pitch, gap, half = .16, .495, 27.0, 20.0                              # the view; planes of 40 x 40 um, 27 um apart
    centre = pB.mean(0)
    flat = [(x - centre) * RB_UM for x in (pA, pB)]

    def project(xy, z):
        cy, sy, sp, cp = np.cos(yaw), np.sin(yaw), np.sin(pitch), np.cos(pitch)
        x, y = xy[..., 0], xy[..., 1]
        X, Y = cy * x - sy * y, sy * x + cy * y
        f = 9 * (half + gap) / (9 * (half + gap) + Y * cp - z * sp)
        return np.stack([X * f, (Y * sp + z * cp) * f], -1)

    square = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    ticks = np.arange(0, 2 * half + 1, 10)                                     # labels on the front and left edges
    front = np.c_[ticks - half, np.full(len(ticks), -half - 3.2)]
    side = np.c_[np.full(len(ticks), -half - 3.4), ticks - half]
    extent = np.concatenate([project(square, -gap / 2), project(square, gap / 2), project(front, -gap / 2), project(side, -gap / 2)])
    lo, hi = extent.min(0), extent.max(0)
    left, bottom, width, height = .58, .2, 5.66, 6.25
    scale = min(width / (hi - lo)[0], height / (hi - lo)[1])
    origin = np.array([left + width / 2, bottom + height / 2]) - scale * (lo + hi) / 2
    at = lambda xy, z: origin + scale * project(xy, z)  # noqa: E731

    def ground(z, colour, order_):
        ax.add_patch(plt.Polygon(at(square, z), color=colour, alpha=.06, lw=0, zorder=order_))
        for v in np.arange(-half, half + 1, 5):
            for line in (np.array([[v, -half], [v, half]]), np.array([[-half, v], [half, v]])):
                ax.plot(*at(line, z).T, color="#8A8A8A", alpha=.35, lw=.4, zorder=order_ + .1)

    def array(xy, z, pos, members, colour, order_):
        """Interactions at the height of the plane; atoms above all links, so that no number is hidden."""
        s = at(xy, z)
        K, r = interaction(pos), distances(pos)
        for a, b in zip(*np.nonzero(np.triu(r <= 1, 1))):
            inside = a in members and b in members
            ax.plot(*s[[a, b]].T, color=MARK if inside else colour, lw=3 if inside else 2.4 * K[a, b],
                    alpha=1 if inside else .65, zorder=order_, solid_capstyle="round")
        centre_ = members[0] if len(members) else -1
        for a, (u, v) in enumerate(s):
            if a in members:
                ax.scatter(u, v, s=215 if a == centre_ else 165, color=MARK, alpha=.6 if a == centre_ else .28, linewidths=0, zorder=7)
            ax.scatter(u, v, s=92, color=colour, edgecolors=MARK if a == centre_ else "white", linewidths=1.6 if a == centre_ else .6, zorder=8)
            say(u, v - .015, str(a + 1), ha="center", fontsize=6.5, color="white", weight="bold", zorder=9)

    ground(-gap / 2, GREEN, 0)
    ground(gap / 2, BLUE, 2)
    for t_, f_, s_ in zip(ticks, front, side):
        unit_ = " µm" if t_ == ticks[-1] else ""
        say(*at(f_, -gap / 2), f"{t_:.0f}{unit_}", ha="center", fontsize=6, color="#555555")
        say(*at(s_, -gap / 2), f"{t_:.0f}{unit_}", ha="right", fontsize=6, color="#555555")
    top_, low = at(flat[0], gap / 2), at(flat[1], -gap / 2)
    for a, b in zip(*np.nonzero(P > 1e-12)):
        if (a, b) != (i, j):
            ax.plot(*np.array([top_[a], low[b]]).T, color=ORANGE, alpha=.28, lw=.25 + 1.6 * P[a, b] * B.n, zorder=3, solid_capstyle="round")
    ax.plot(*np.array([top_[i], low[j]]).T, color=ORANGE, lw=.25 + 2.4 * P[i, j] * B.n, zorder=3.5, solid_capstyle="round")
    say(*(.45 * top_[i] + .55 * low[j]), f"{100 * P[i, j]:.1f}%", ha="center", fontsize=6.5, zorder=9.5,
        bbox=dict(boxstyle="square,pad=.18", fc="#F6D2AE", ec=ORANGE, lw=.6))
    array(flat[1], -gap / 2, pB, [], GREEN, 1)
    array(flat[0], gap / 2, pA, mA, BLUE, 5)
    say(.08, 6.58, f"$A$: stored, {A.n} atoms", color=BLUE, fontsize=8.5)
    say(3.3, 6.58, f"$B$: new, {B.n} atoms", color=GREEN, fontsize=8.5)

    # (b) interactions, (c) one entry of the cost
    k2 = lambda v: "1" if v > .995 else (f"{v:.1f}"[1:] if v >= .05 else "")  # noqa: E731
    names = lambda n: range(1, n + 1)  # noqa: E731
    cw, ch, top = .325, .268, 6.5
    xa, xb, xe = 6.98, 10.02, 15.02                                            # left edges of K^A, K^B and the environments
    order_A = np.r_[mA, np.setdiff1d(np.arange(A.n), mA)]                     # the chosen environment first, so it is one block
    heat(A.K[np.ix_(order_A, order_A)], xa, top, cw, ch, BLUE, k2, rows=(order_A + 1, BLUE), size=6)
    heat(B.K, xb, top, cw, ch, GREEN, k2, rows=(names(B.n), GREEN), size=6)
    say(xa + A.n * cw / 2, top + .2, "$K^A$", ha="center", color=BLUE)
    say(xb + B.n * cw / 2, top + .2, "$K^B$", ha="center", color=GREEN)
    box(xa, top, len(mA) * cw, len(mA) * ch)
    under = xa + A.n * cw / 2                                                  # the free space under K^A
    say(under, top - A.n * ch - .24, rf"outlined: $\mathcal{{E}}^A_{{{i + 1}}}$", ha="center", color=MARK, fontsize=8)
    say(under, 3.6, rf"$c(\mathcal{{E}}^A_{{{i + 1}}},\mathcal{{E}}^B_{{{j + 1}}})={value:.2f}$", ha="center")
    say(under, 2.99, rf"$D_0=\sum\,\pi_{{ij}}c_{{ij}}={d0:.2f}$", ha="center")
    ew = .3
    for M, y, colour, members, label in ((kA, top, BLUE, mA, rf"$\mathcal{{E}}^A_{{{i + 1}}}$"),
                                         (moved, top - (B.n - 6) * ch, GREEN, mB, rf"$\mathcal{{E}}^B_{{{j + 1}}}$")):
        heat(M, xe, y, ew, ch, colour, k2, rows=(members + 1, colour), size=6)
        if colour == BLUE:
            box(xe, y, 6 * ew, 6 * ch)
        say(xe + 6 * ew + .12, y - 3 * ch, label, color=colour, fontsize=10)

    # (d) all costs and the plan
    w, h, y = .37, .255, 2.1
    for M, x, colour, fmt, top_value in ((C, xa, ORANGE, lambda v: f"{v:.1f}", C.max() * 1.15),
                                         (unit * P, 12.72, INK, lambda v: ("" if v < 1e-9 else f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}"), 1.3 * (unit / B.n))):
        heat(M, x, y, w, h, colour, fmt, top_value, rows=(names(A.n), BLUE), cols=(names(B.n), GREEN), size=6)
        ax.add_patch(plt.Rectangle((x + j * w, y - (i + 1) * h), w, h, fill=False, ec=ORANGE, lw=1.6, zorder=6))

    for x, y_, title in ((.05, 7.0, "(a) Transport plan between atoms"), (6.72, 7.0, "(b) Interactions $K$"),
                         (14.72, 7.0, "(c) Cost of one pair"), (6.72, 2.5, "(d) Costs $c_{ij}$"),
                         (12.45, 2.5, rf"Plan ${unit}\,\pi_{{ij}}$")):
        say(x, y_, title, weight="bold")
    save(fig, "transport")
    long = [[name, a + 1, b + 1, f"{M[a, b]:.8g}"] for name, M in (("K_A", A.K), ("K_B", B.K), ("cost c", C), ("plan pi", P)) for a in range(len(M)) for b in range(M.shape[1])]
    long += [["position A (turned, Rb)", a + 1, k + 1, f"{pA[a, k]:.8g}"] for a in range(A.n) for k in range(2)]
    values("fig2_transport", ["matrix", "row", "column", "value"], long + [["D0", "", "", f"{d0:.8g}"]])
    print(f"transport: D0 = {d0:.6f}, shown pair A{i + 1}-B{j + 1}, c = {value:.4f}, A{mA + 1} B{mB + 1}, unit {unit}")


def differences():
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 1.72), sharex=True, sharey=True)
    out, ticks, groups = [], [], []
    y = 0
    for k, head in ((1, "One pulse"), (3, "Best of three")):
        groups.append((head, y - 3))                                  # middle of the five rows below
        for s in ("w1_degree", "two_numbers", "GW", "FGW_0.5", "fixed"):
            y -= 1
            name = "Generic pulse" if (k, s) == (1, "fixed") else NAME[s]
            ticks.append((y, name))
            for t, ax in zip((1, 2, 3), axes):
                for which, off, colour, fill in (("test", .17, BLUE, "white"), ("further", -.17, ORANGE, ORANGE)):
                    d, lo, hi = (100 * v for v in summary(which, t, k, s)[2])
                    ax.plot([lo, hi], [y + off] * 2, color=colour, lw=1, zorder=1)
                    ax.plot(d, y + off, "o", ms=3.3, color=colour, mfc=fill, mew=.8, zorder=2, label=which)
                    out.append([which, f"{t}pi", k, name.replace("$", ""), d, lo, hi])
        y -= .5
    for t, ax in zip((1, 2, 3), axes):
        ax.axvline(0, color="#8A8A8A", lw=.6, zorder=0)
        ax.set_title(OMEGA + PI[t])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set(xlim=(-2.4, 5.2), xticks=(-2, 0, 2, 4), ylim=(y - .1, -.35))
    axes[0].set_yticks([v[0] for v in ticks], [v[1] for v in ticks], ha="left")
    axes[0].tick_params(axis="y", pad=57)
    for head, mid in groups:
        axes[0].text(.012, mid, head, transform=blended_transform_factory(fig.transFigure, axes[0].transData), rotation=90,
                     ha="left", va="center", style="italic", clip_on=False)
    h, n = axes[0].get_legend_handles_labels()
    fig.legend(h[:2], ["test", "further"], loc="lower left", bbox_to_anchor=(-.01, -.01), handlelength=.7, labelspacing=.15, borderpad=.1)
    fig.text(.625, .015, "Mean loss minus that of $D_0$ (percentage points)", ha="center", va="bottom")
    fig.subplots_adjust(left=.285, right=.995, top=.9, bottom=.185, wspace=.1)
    save(fig, "differences")
    values("fig5_differences", ["set", "duration", "pulses tried", "method", "difference to D0 (points)", "95% low", "95% high"], out)


def pair(height=1.25, **space):
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, height))
    fig.subplots_adjust(**(dict(left=.095, right=.99, top=.89, wspace=.3) | space))
    return fig, axes


def tries():
    fig, (a, b) = pair(bottom=.52, top=.87)
    ks, sizes, out = (1, 2, 3, 5, 10), (16, 32, 64), []
    handles = {}
    for s in ("D0", "w1_degree", "two_numbers", "fixed"):
        y = [100 * NEW["2pi"][f"best of {k}"][s]["mean_loss"] for k in ks]
        handles[NAME[s] if s != "D0" else "$D_0$"], = a.plot(ks, y, "-" + LOOK[s][1], color=LOOK[s][0])
        out += [["a", s, k, v] for k, v in zip(ks, y)]
    y = [100 * FGW["further"]["2pi"][f"best of {k}"]["FGW_0.5"]["mean_loss"] for k in ks]
    handles[NAME["FGW_0.5"]], = a.plot(ks, y, ":" + LOOK["FGW_0.5"][1], color=LOOK["FGW_0.5"][0], ms=5, zorder=3)
    out += [["a", "FGW_0.5", k, v] for k, v in zip(ks, y)]
    for s in ("D0", "two_numbers", "fixed", "fixed, same size"):                 # W1 was not run on large arrays
        y = [100 * LARGE[f"2pi_{n}"]["short list"]["3, 0.05"][s]["mean_loss"] for n in sizes]
        if s in LOOK:
            b.plot(range(3), y, "-" + LOOK[s][1], color=LOOK[s][0])
        else:
            handles["List from same size"], = b.plot(range(3), y, "--o", color=INK, mfc="white")
        out += [["b", s, n, v] for n, v in zip(sizes, y)]
    y = [100 * FGW["large"][f"2pi_{n}"]["3, 0.05"]["FGW_0.5"]["mean_loss"] for n in sizes]
    b.plot(range(3), y, ":" + LOOK["FGW_0.5"][1], color=LOOK["FGW_0.5"][0], ms=5, zorder=3)
    out += [["b", "FGW_0.5", n, v] for n, v in zip(sizes, y)]
    a.set(xticks=ks, yticks=(0, 2, 4), ylim=(0, 4.5), xlabel="pulses tried", ylabel="mean loss (%)", title="(a) Number of pulses tried")
    b.set(xticks=range(3), xticklabels=sizes, yticks=(0, 4, 8), ylim=(0, 8), xlim=(-.15, 2.15), xlabel="atoms in the target", title="(b) Larger arrays")
    fig.legend(handles.values(), handles.keys(), ncol=3, loc="lower center", bbox_to_anchor=(.5, -.015), labelspacing=.25, borderpad=.1, columnspacing=.8, handlelength=1.5)
    save(fig, "tries")
    values("fig6_tries", ["panel", "method", "pulses tried (a) or atoms (b)", "mean loss (%)"], out)


def limits():
    fig, (a, b) = pair(1.3, bottom=.43, wspace=.33, top=.875)
    allowed, out = ("all sources", "no relative, no D0 < 0.3", "other families", "other classes"), []
    for t, colour, mark in ((1, BLUE, "o"), (2, ORANGE, "s"), (3, GREEN, "^")):
        one = TEST[f"{t}pi"]["one pulse"]
        y = [100 * one[x + ", 0.05"]["D0"]["mean_loss"] for x in allowed]
        generic = 100 * one["all sources, 0.05"]["generic pulse"]["mean_loss"]
        a.plot(range(4), y, "-" + mark, color=colour, label=PI[t])
        a.axhline(generic, color=colour, lw=.8, ls=(0, (4, 2)))
        out += [["a", f"{t}pi", x, v] for x, v in zip((*allowed, "generic pulse"), (*y, generic))]
    a.set(ylim=(0, 6), xlim=(-.2, 3.2), ylabel="mean loss (%)", title="(a) Sources allowed")
    a.set_xticks(range(4), ["all", "no\nnear", "other\nfamily", "other\nclass"], linespacing=1.0)
    same = [REAL[str(e)] for e in (5, *range(10, 19))]                             # one set of detection errors, most shots
    x, r = [v["sweep (us)"] for v in same], np.array([v["reach"] for v in same])
    b.errorbar(x, r[:, 0], [r[:, 0] - r[:, 1], r[:, 2] - r[:, 0]], fmt="-o", color=INK, capsize=1.5, lw=1, label="measured")
    out += [["b", "measured", *v] for v in zip(x, *r.T)]
    weak = REACH["weakened to the gain of 5 us"]
    for s in sorted({v["sweep (us)"] for v in weak}):
        y = np.mean([v["reach"][0] for v in weak if v["sweep (us)"] == s])
        b.plot(s, y, "D", color=ORANGE, mfc="white", label="weakened" if s == .5 else None)
        out.append(["b", "weakened", s, y])
    b.set(xticks=range(6), xlim=(0, 5.3), ylim=(3, 6), xlabel="sweep time (µs)", ylabel="atoms needed", title="(b) Measured data")
    for ax, x in ((a, .28), (b, .765)):
        fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="lower center", bbox_to_anchor=(x, -.015), borderpad=.1,
                   columnspacing=.7, handlelength=1.2)
    save(fig, "limits")
    values("fig7_limits", ["panel", "duration, or kind of data", "sources allowed (a) or sweep time in us (b)", "mean loss % (a) or atoms for 90% of the gain (b)", "95% low", "95% high"], out)


# ------------------------------------------------------------------ tables
def write_table(name, columns, head, groups, key, better):
    """The best value of each column as printed is bold, ties included."""
    L = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *head]
    for title, rows in groups:
        L += [r"\midrule"] + ([rf"\multicolumn{{{len(rows[0])}}}{{@{{}}l}}{{\emph{{{title}}}}}\\"] if title else [])
        top = [better(key(r[i]) for r in rows) for i in range(1, len(rows[0]))]
        L += [" & ".join([r[0]] + [rf"\textbf{{{c}}}" if key(c) == v else c for c, v in zip(r[1:], top)]) + r"\\" for r in rows]
    (PAPER / "tables").mkdir(exist_ok=True)
    (PAPER / "tables" / f"{name}.tex").write_text("% written by scripts/plot_short_paper.py; do not edit\n" + "\n".join([*L, r"\bottomrule", r"\end{tabular}"]) + "\n")


def tables():
    three = r" & $\pi$ & $2\pi$ & $3\pi$"
    groups, out = [], []
    for k, title in ((1, "One pulse"), (3, "Best of three pulses")):
        rows = []
        for s in NAME:
            name = "Generic pulse" if (k, s) == (1, "fixed") else NAME[s]
            cells = [(w, t, *summary(w, t, k, s)[:2]) for w in ("test", "further") for t in (1, 2, 3)]
            rows.append([name] + [f"{100 * m:.1f}\\,/\\,{100 * v:.0f}" for _, _, m, v in cells])
            out += [[w, f"{t}pi", k, name.replace("$", ""), 100 * m, 100 * v] for w, t, m, v in cells]
        groups.append((title, rows))
    write_table("main", r"@{}l@{\hskip 5pt}ccc@{\hskip 7pt}ccc@{}",
                [r" & \multicolumn{3}{c}{Test, 100 targets} & \multicolumn{3}{c@{}}{Further, 200 targets}\\", "Chosen by" + three * 2 + r"\\"],
                groups, lambda c: float(c.split("\\")[0]), min)
    values("table1_main", ["set", "duration", "pulses tried", "method", "mean loss (%)", "targets served (%)"], out)

    cells = {s: [(w, t, RANK[f"{t}pi_0.05"]["auc"][w][s]) for w in ("all", "look-alike") for t in (1, 2, 3)] for s in list(NAME)[:5]}
    write_table("auc", "@{}lcccccc@{}", [r" & \multicolumn{3}{c}{All pairs} & \multicolumn{3}{c@{}}{Look-alike pairs}\\", "Distance" + three * 2 + r"\\"],
                [(None, [[NAME[s]] + [f"{v[0]:.2f}" for *_, v in c] for s, c in cells.items()])], float, max)
    values("table2_auc", ["pairs", "duration", "distance", "AUC", "95% low", "95% high"], [[w, f"{t}pi", s, *v] for s, c in cells.items() for w, t, v in c])

    rows, out = [], []
    for s, name in (("D0, best of 3", "Three nearest by $D_0$"), ("D0", "Nearest by $D_0$"), ("w1_degree", "Nearest by $W_1$ of degrees"),
                    ("two_numbers", "Nearest by two numbers"), ("generic pulse", "Generic pulse"), ("fixed list, best of 3", "Fixed list of three"),
                    ("random source", "Random stored pulse"), ("random pulse", "Random pulse")):
        v = [TEST[f"{t}pi"]["tune"][s]["0.05"] for t in (1, 2, 3)]
        rows.append([name] + [f"{x['evaluations'] + 1e-9:.1f} ({100 * x['failed']:.0f})" for x in v])
        out += [[f"{t}pi", s, x["evaluations"], 100 * x["failed"]] for t, x in zip((1, 2, 3), v)]
    write_table("tuning", "@{}lccc@{}", ["Start" + three + r"\\"], [(None, rows)], lambda c: float(c.split()[0]), min)
    values("table3_tuning", ["duration", "start", "evaluations", "runs that fail (%)"], out)


if __name__ == "__main__":
    task()
    transport()
    differences()
    tries()
    limits()
    tables()
