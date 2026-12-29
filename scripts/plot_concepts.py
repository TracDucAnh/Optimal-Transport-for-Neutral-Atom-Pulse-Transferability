"""Two explanatory figures, drawn from real arrays, pulses and losses of the calibration split:

  motivation   a library of stored pulses, a new array, and what each stored pulse would lose on it
  baselines    what every way of choosing looks at, and which pulse it takes for the same array

Written to figures/. The array was picked because the choosers disagree on it;
averages over all targets are in the results, not here.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays import choose  # noqa: E402
from atomarrays.dataset import load  # noqa: E402
from atomarrays.evaluate import DATA, Split  # noqa: E402
from atomarrays.geometry import distances, interaction  # noqa: E402
from atomarrays.transport import Array  # noqa: E402
from scripts.run_stage5 import best_pulse  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "custom",
                     "mathtext.it": "Times New Roman:italic", "mathtext.rm": "Times New Roman",
                     "mathtext.bf": "Times New Roman:bold", "pdf.fonttype": 42, "font.size": 21})
INK, SOFT, BLUE, GREEN, ORANGE, PALE = "#222222", "#666666", "#2F6DB5", "#2E8B57", "#C8691C", "#f3f5f8"
TARGET, TURNS = "square-009", 2
RECORDS = {r["id"]: r for r in load(DATA / "arrays.jsonl")}


def pretty(i):
    return RECORDS[i]["family"].replace("_", " ")


def atoms(ax, i, box, colour, size=60, ring=None):
    """Draw an array inside box = (x, y, width, height) of an axis in inches."""
    pos = np.array(RECORDS[i]["positions"])
    pos = pos - (pos.max(0) + pos.min(0)) / 2
    x, y, w, h = box
    scale = min(w / max(np.ptp(pos[:, 0]), 1.2), h / max(np.ptp(pos[:, 1]), 1.2))
    q = pos * scale + [x + w / 2, y + h / 2]
    d = distances(pos)
    for a in range(len(q)):
        for b in range(a):
            if d[a, b] <= 1:
                ax.plot(*q[[a, b]].T, color="#9a9a9a", lw=1.6, zorder=2)
    ax.scatter(*q.T, s=size, color=colour, edgecolor="white", lw=0.8, zorder=3)
    if ring is not None:
        ax.scatter(*q[ring].T, s=size * 1.6, facecolor="none", edgecolor=ORANGE, lw=2.6, zorder=4)
    return q


def pulse(ax, i, box, lw=2):
    """Drive (blue, filled) and detuning (orange) of a stored pulse over time."""
    theta = best_pulse(i, TURNS)
    x, y, w, h = box
    omega, delta = np.r_[0, theta[:4], 0], theta[4:]
    t = x + w * np.linspace(0, 1, 6)
    ax.fill_between(t, y, y + h * omega, color=BLUE, alpha=0.25, lw=0, zorder=2)
    ax.plot(t, y + h * omega, color=BLUE, lw=lw, zorder=3)
    ax.plot(x + w * np.linspace(0, 1, 5), y + h * (0.5 + delta / 8), color=ORANGE, lw=lw, zorder=3)


def card(ax, x, y, w, h, face=PALE, edge="#c5cbd3", lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=face, ec=edge, lw=lw))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def save(fig, name):
    for path in (f"figures/{name}.png", f"figures/{name}.pdf"):
        fig.savefig(ROOT / path, dpi=170)
    plt.close(fig)


def motivation(split, row):
    fig, ax = canvas(17, 5.9)
    shown = ["chain", "ring", "honeycomb", "ladder", "random_filling", "triangular", "kagome", "pairs", "lieb",
             "triangles", "random", "sparse_lattice"]
    by_family = {}
    for s in split.sources:
        by_family.setdefault(RECORDS[s]["family"], s)
    ax.text(3.05, 5.62, "A library of optimised pulses", ha="center", va="center", fontsize=25, weight="bold")
    for k, f in enumerate(shown):
        x, y = 0.08 + (k % 4) * 1.5, 3.72 - (k // 4) * 1.6
        card(ax, x, y, 1.42, 1.52)
        atoms(ax, by_family[f], (x + 0.26, y + 0.76, 0.9, 0.58), BLUE, 38)
        pulse(ax, by_family[f], (x + 0.16, y + 0.12, 1.1, 0.42))
    ax.text(3.05, 0.27, "100 arrays, each with its own pulse", ha="center", va="center")
    ax.text(8.05, 5.62, "A new array", ha="center", va="center", fontsize=25, weight="bold")
    card(ax, 7.0, 3.35, 2.1, 1.95, "#eaf5ee", GREEN, 2)
    atoms(ax, TARGET, (7.45, 3.75, 1.2, 1.15), GREEN, 190)
    ax.add_patch(FancyArrowPatch((6.12, 4.32), (6.95, 4.32), arrowstyle="-|>", mutation_scale=26, lw=2.6, color=INK))
    ax.text(6.52, 4.72, "?", ha="center", va="center", fontsize=40, weight="bold", color=ORANGE)
    for y, head, text in ((2.72, "Optimise again?", "slow for every new array"),
                          (1.8, "Try all 100 pulses?", "100 runs for every new array"),
                          (0.88, "Reuse one pulse?", "one run, but which pulse?")):
        ax.text(8.05, y, head, ha="center", va="center", fontsize=22, weight="bold",
                color=ORANGE if head.startswith("Reuse") else INK)
        ax.text(8.05, y - 0.36, text, ha="center", va="center", fontsize=20, color=INK)
    ax.text(13.7, 5.62, "What each stored pulse loses on it", ha="center", va="center", fontsize=25, weight="bold")
    b = fig.add_axes([10.85 / 17, 0.86 / 5.9, 6.0 / 17, 4.42 / 5.9])
    loss = 100 * split.loss[TURNS][row]
    order = np.argsort(loss)
    ok = loss[order] <= 5
    b.bar(np.arange(100), loss[order], width=0.8, color=np.where(ok, BLUE, "#b9bec6"))
    b.axhline(5, color=INK, lw=1.6, ls="--")
    b.text(6, 5.5, "5%: good enough", va="bottom", fontsize=20)
    near = split.signal["D0"][row].argmin()
    at = int(np.flatnonzero(order == near)[0])
    b.annotate("nearest by local\nsurroundings: " + f"{loss[near]:.1f}%", (at, loss[near] + 0.3), (at - 0.6, 12.5), fontsize=21,
               color=INK, va="bottom", arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.6, shrinkB=1, relpos=(0.02, 0)))
    b.annotate(f"worst: {loss.max():.0f}%", (99, loss.max()), (60, loss.max() - 1.6), fontsize=21, va="center",
               arrowprops=dict(arrowstyle="-", color=SOFT, lw=1.5))
    b.set(xlim=(-1, 100), ylim=(0, loss.max() * 1.03), ylabel="loss (%)", xlabel="the 100 stored pulses, best to worst",
          xticks=[])
    b.spines[["top", "right"]].set_visible(False)
    print("motivation:", TARGET, "pulses within 5%:", int(ok.sum()), "median", round(np.median(loss), 1), "D0 rank", at + 1)
    save(fig, "motivation")


def baselines(split, row):
    loss = 100 * split.loss[TURNS][row]
    fixed = choose.fixed_list_left_out(split.loss[TURNS], 3)[row]
    near = {k: int(split.signal[k][row].argmin()) for k in ("D0", "GW", "two_numbers", "w1_degree")}
    typical = int(np.argsort(loss)[50])
    arr = {i: Array(RECORDS[i]["positions"]) for i in (TARGET, *(split.sources[j] for j in near.values()))}
    w, h, gap = 4.12, 3.72, 0.13
    fig, ax = canvas(17, 2 * h + 0.28)

    def panel(k, title, idea, pick, value):
        x, y = 0.04 + (k % 4) * (w + 0.146), 0.08 + (1 - k // 4) * (h + gap)
        ours = k == 7
        card(ax, x, y, w, h, "#fdf4ec" if ours else PALE, ORANGE if ours else "#c5cbd3", 2.4 if ours else 1.2)
        ax.text(x + 0.14, y + h - 0.28, title, va="center", fontsize=23, weight="bold")
        ax.text(x + 0.14, y + h - 0.66, idea, va="center", fontsize=19.5, color=INK)
        ax.plot([x + 0.14, x + w - 0.14], [y + 0.84] * 2, color="#c5cbd3", lw=1.2)
        ax.text(x + 0.14, y + 0.57, pick, va="center", fontsize=20)
        ax.text(x + 0.14, y + 0.23, value, va="center", fontsize=20, weight="bold")
        return x, y + 0.92

    def pair(x, y, source):
        """Source and target, small, at the left of the panel."""
        atoms(ax, split.sources[source], (x + 0.22, y + 1.12, 0.72, 0.62), BLUE, 46)
        atoms(ax, TARGET, (x + 0.22, y + 0.12, 0.72, 0.62), GREEN, 46)

    def inset(x, y, dx, dy, width, height):
        return fig.add_axes([(x + dx) / 17, (y + dy) / fig.get_figheight(), width / 17, height / fig.get_figheight()])

    x, y = panel(0, "Start afresh", "ignore the library", "random pulse, then optimise", "about 30 runs, 1 in 3 fails")
    rng = np.random.default_rng(3)
    t = np.linspace(0, 1, 60)
    ax.plot(x + 0.45 + 3.2 * t, y + 0.2 + 1.45 * (0.93 * np.exp(-4 * t) + 0.05 + 0.05 * np.abs(rng.normal(size=60)) * np.exp(-3 * t)),
            color=BLUE, lw=3)
    ax.plot([x + 0.4, x + 0.4, x + 3.8], [y + 1.75, y + 0.15, y + 0.15], color=INK, lw=1.4)
    ax.text(x + 2.2, y + 1.3, "loss while tuning\n(sketch)", fontsize=19, ha="center", va="center", color=INK)

    x, y = panel(1, "Random source", "any stored pulse", f"e.g. {pretty(split.sources[typical])}", f"median loss {np.median(loss):.1f}%")
    rng = np.random.default_rng(1)
    for k, s in enumerate(rng.choice(len(split.sources), 7, replace=False)):
        cx, cy = x + 0.2 + (k % 4) * 0.96, y + 0.98 * (1 - k // 4) + 0.04
        atoms(ax, split.sources[s], (cx + 0.1, cy + 0.12, 0.62, 0.6), BLUE, 30)
    ax.text(x + 3.48, y + 0.46, "?", fontsize=44, ha="center", va="center", color=ORANGE, weight="bold")

    x, y = panel(2, "Generic pulse", "one pulse, best on average", "always the same stored pulse", f"loss {loss[fixed[0]]:.1f}%")
    pulse(ax, split.sources[fixed[0]], (x + 0.2, y + 0.45, 1.35, 1.0), 3)
    for k, s in enumerate(("ring-037", TARGET, "random-006")):
        yy = y + 1.23 - 0.61 * k
        atoms(ax, s, (x + 2.95, yy, 0.62, 0.46), GREEN, 28)
        ax.add_patch(FancyArrowPatch((x + 1.7, y + 0.95), (x + 2.8, yy + 0.23), arrowstyle="-|>", mutation_scale=18, lw=2, color=SOFT))

    x, y = panel(3, "Fixed list of three", "same three for every array", "try all three, keep the best", f"loss {loss[fixed].min():.1f}%")
    for k, s in enumerate(fixed):
        pulse(ax, split.sources[s], (x + 0.2 + 1.3 * k, y + 0.62, 1.12, 0.95), 2.6)
        ax.text(x + 0.76 + 1.3 * k, y + 0.28, f"{loss[s]:.1f}%", fontsize=20, ha="center", va="center")

    s = near["two_numbers"]
    x, y = panel(4, "Two numbers", "two averages of each array", f"nearest: {pretty(split.sources[s])}", f"loss {loss[s]:.1f}%")
    pair(x, y, s)
    ax.text(x + 1.98, y + 1.72, "mean\ndegree", fontsize=18, ha="center", va="center", linespacing=0.9)
    ax.text(x + 3.32, y + 1.72, "nearest\nneighbour", fontsize=18, ha="center", va="center", linespacing=0.9)
    for i, yy in ((split.sources[s], y + 1.13), (TARGET, y + 0.42)):
        ax.text(x + 1.98, yy, f"{arr[i].degree.mean():.2f}", fontsize=25, ha="center", va="center")
        ax.text(x + 3.32, yy, f"{arr[i].nn.mean():.2f} $R_b$", fontsize=25, ha="center", va="center")

    s = near["w1_degree"]
    x, y = panel(5, "Degree distribution", r"one number per atom ($W_1$)", f"nearest: {pretty(split.sources[s])}", f"loss {loss[s]:.1f}%")
    pair(x, y, s)
    b = inset(x, y, 1.35, 0.5, 2.6, 1.28)
    lo = min(arr[split.sources[s]].degree.min(), arr[TARGET].degree.min()) - 0.25
    hi = max(arr[split.sources[s]].degree.max(), arr[TARGET].degree.max()) + 0.25
    for i, colour, up in ((split.sources[s], BLUE, 1), (TARGET, GREEN, 0)):
        deg = np.sort(arr[i].degree)
        level = np.zeros(len(deg))
        for k in range(1, len(deg)):                    # stack atoms of nearly equal degree
            level[k] = level[k - 1] + 1 if deg[k] - deg[k - 1] < 0.04 else 0
        b.scatter(deg, up + 0.15 + 0.16 * level, s=80, color=colour, edgecolor="white", lw=0.8, clip_on=False)
        b.axhline(up, color="#9a9a9a", lw=1.2)
    b.set(xlim=(lo, hi), ylim=(0, 2), yticks=[])
    b.set_xlabel("degree of each atom", fontsize=18, labelpad=0)
    b.tick_params(labelsize=17, pad=1)
    b.patch.set_alpha(0)
    b.spines[["top", "right", "left"]].set_visible(False)

    s = near["GW"]
    x, y = panel(6, "Gromov–Wasserstein", "the matrix of all pairs", f"nearest: {pretty(split.sources[s])}", f"loss {loss[s]:.1f}%")
    pair(x, y, s)
    for k, i in enumerate((split.sources[s], TARGET)):
        b = inset(x, y, 1.3 + 1.42 * k, 0.32, 1.25, 1.25)
        b.imshow(interaction(np.array(RECORDS[i]["positions"])), cmap="Blues" if k == 0 else "Greens", vmin=0, vmax=1)
        b.set(xticks=[], yticks=[])
    ax.text(x + 2.63, y + 1.74, "interaction of all pairs", fontsize=18, ha="center", va="center")

    s = near["D0"]
    x, y = panel(7, r"Environments, $D_0$ (ours)", "each atom with 5 neighbours", f"nearest: {pretty(split.sources[s])}", f"loss {loss[s]:.1f}%")
    src = split.sources[s]
    import ot
    from atomarrays.transport import atom_costs
    a, t_ = arr[src], arr[TARGET]
    cost = atom_costs(a.env[6], t_.env[6])
    plan = ot.emd(a.p, t_.p, cost)
    qa = atoms(ax, src, (x + 0.35, y + 0.25, 1.25, 1.35), BLUE, 85)
    qb = atoms(ax, TARGET, (x + 2.55, y + 0.25, 1.25, 1.35), GREEN, 85)
    for u, v in zip(*np.nonzero(plan > 1e-6)):
        ax.plot(*np.array([qa[u], qb[v]]).T, color=ORANGE, lw=0.8 + 22 * plan[u, v], alpha=0.55, zorder=1)
    for name, j in near.items():
        print(f"{name:12s} {split.sources[j]:22s} loss {loss[j]:.2f}%")
    print("generic/fixed", [split.sources[j] for j in fixed], np.round(loss[fixed], 2))
    save(fig, "baselines")


if __name__ == "__main__":
    split = Split("calibration", json.loads((DATA / "stage4" / "frozen.json").read_text())["spreads"])
    row = list(split.targets).index(TARGET)
    motivation(split, row)
    baselines(split, row)
