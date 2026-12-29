"""TikZ illustration of the 17 families for short_paper/. Every other figure and all tables: plot_short_paper.py.

  make_short_paper.py      writes short_paper/figures/families.tex from results/
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import load  # noqa: E402
from atomarrays.geometry import distances  # noqa: E402

OUT = ROOT / "short_paper" / "figures"
ARRAYS = ROOT / "short_paper" / "results" / "raw" / "1_simulation" / "arrays.jsonl"
R = {r["id"]: r for r in load(ARRAYS)}


def turn(pos):
    """Long side horizontal."""
    p = pos - pos.mean(0)
    best = min(np.linspace(0, np.pi, 181), key=lambda a: np.ptp(p @ [-np.sin(a), np.cos(a)]))
    c, s = np.cos(best), np.sin(best)
    p = p @ np.array([[c, -s], [s, c]])
    return p - (p.max(0) + p.min(0)) / 2


def drawing(pos, at, box, colour, size, bonds=True, longest=9.0, numbers=False):
    """Atoms and blockade bonds, scaled into a box of (width, height) cm centred at `at`."""
    span = np.maximum(np.ptp(pos, 0), 1e-9)
    s = min(box[0] / span[0], box[1] / span[1], longest)
    q = pos * s + at
    r, out = distances(pos), []
    for i in range(len(pos)):
        for j in range(i):
            if bonds and r[i, j] <= 1:
                out.append(rf"\draw[bond]({q[i][0]:.3f},{q[i][1]:.3f})--({q[j][0]:.3f},{q[j][1]:.3f});")
    for k, (x, y) in enumerate(q):
        out.append(rf"\node[atom,fill={colour},minimum size={size}mm] at ({x:.3f},{y:.3f}){{{k + 1 if numbers else ''}}};")
    return out, q


def write(name, lines):
    (OUT / f"{name}.tex").write_text("% written by scripts/make_short_paper.py; do not edit\n" + "\n".join(lines) + "\n")


def families():
    rows = [("Lines", ["chain", "ring", "ladder", "triangular_ladder"], "src"),
            ("Regular", ["square", "triangular", "honeycomb", "kagome", "lieb"], "acc"),
            ("Irregular", ["random_filling", "displaced_lattice", "random"], "tgt"),
            ("Clustered", ["pairs", "triangles", "mixed_groups"], "plum"),
            ("Sparse", ["sparse_lattice", "sparse_random"], "ink")]
    title = {"triangular_ladder": "tri.\\ ladder", "random_filling": "random filling", "displaced_lattice": "displaced lattice", "lieb": "Lieb",
             "mixed_groups": "mixed groups", "sparse_lattice": "lattice", "sparse_random": "random"}
    L, y = [r"\begin{tikzpicture}[x=1cm,y=1cm]"], 0.0

    def cell(name, x, width, colour, y):
        have = [r for r in R.values() if r["family"] == name and r["n"] in (8, 10, 12)]
        pick = min(have, key=lambda r: (abs(r["n"] - (12 if name in ("ring", "triangles", "honeycomb", "kagome", "lieb") else 10)), r["id"]))
        return drawing(turn(np.array(pick["positions"])), np.array([x, y]), (width, .72), colour, 1.45, longest=.62)[0] \
            + [rf"\node[small] at ({x:.2f},{y - .56:.2f}){{{title.get(name, name)}}};"]
    for block in ((0,), (1,), (2,), (3, 4)):
        x = .55
        for b in block:
            label, names, colour = rows[b]
            step = {0: 2.05, 1: 1.64, 2: 2.73, 3: 1.62, 4: 1.45}[b]
            L.append(rf"\node[small,rotate=90,text={colour}] at ({x - .38:.2f},{y:.2f}){{\textbf{{{label}}}}};")
            for k, name in enumerate(names):
                L += cell(name, x + step * (k + .5), step - .32, colour, y)
            x += step * len(names) + .47
        y -= 1.32
    write("families", L + [r"\end{tikzpicture}"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    families()
