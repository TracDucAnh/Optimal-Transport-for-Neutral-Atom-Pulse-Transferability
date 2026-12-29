"""Stage 6 in one figure: figures/stage6.{pdf,png} (locked shots)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "custom",
                     "mathtext.it": "Times New Roman:italic", "mathtext.rm": "Times New Roman",
                     "pdf.fonttype": 42, "font.size": 21, "axes.spines.top": False, "axes.spines.right": False})
INK, BLUE, ORANGE, GREEN, GREY = "#333333", "#2F6DB5", "#C8691C", "#2E8B57", "#8A8A8A"
SIZES = (1, 2, 3, 4, 6, 9, 13)
LONG = [str(e) for e in (5, *range(10, 19))]            # equal number of training shots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("choosing", "locked"), default="locked")
    part = parser.parse_args().part
    data = ROOT / "data" / "stage6"
    res = json.loads((data / f"results_{part}.json").read_text())
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 5))
    for e, colour, mark in (("5", BLUE, "o"), ("10", ORANGE, "s"), ("18", GREEN, "^")):
        g = res[e]["gain"]
        a.plot(SIZES, [g[f"m{m}"][0] for m in SIZES], "-" + mark, color=colour, lw=3, ms=10,
               label=f"{res[e]['sweep (us)']:.1f} µs")
        a.plot([14.2], [g["degree"][0]], mark, color="white", mec=colour, mew=2.6, ms=11, clip_on=False)
    a.text(14.2, 6, "degree\nonly", ha="center", va="center", fontsize=19, linespacing=0.9)
    a.set(xticks=(1, 3, 6, 9, 13), xlim=(0.5, 15.2), ylim=(0, 56), xlabel="atoms in the environment, $m$",
          ylabel="information gained\n(millibits per atom)")
    a.legend(frameon=False, loc="lower center", borderpad=0, labelspacing=0.2, bbox_to_anchor=(0.6, 0.0))
    a.set_title("(a) What an atom sees", loc="left", fontsize=23)

    t = [res[e]["sweep (us)"] for e in LONG]
    r = np.array([res[e]["reach"] for e in LONG])
    b.errorbar(t, r[:, 0], [r[:, 0] - r[:, 1], r[:, 2] - r[:, 0]], fmt="-o", color=BLUE, lw=3, ms=9, capsize=4, elinewidth=2)
    b.set(ylim=(1, 6.5), xlim=(0, 5.2), xticks=range(6), xlabel="sweep time (µs)", ylabel="atoms for 90% of the gain")
    b.set_title("(b) How far it sees", loc="left", fontsize=23)

    for e, colour, mark in (("5", BLUE, "o"), ("10", ORANGE, "s"), ("16", GREEN, "^")):
        q = json.loads((data / f"pairs_{part}_{e}.json").read_text())["quarters"]
        c.plot([x["D0"] for x in q], [100 * x["rms difference"] for x in q], "-" + mark, color=colour, lw=3, ms=10,
               label=f"{res[e]['sweep (us)']:.1f} µs")
    c.set(ylim=(0, 11), xlim=(0.4, 2.3), xlabel="$D_0$ between two arrays", ylabel="difference in excited\nshare (rms, points)")
    c.legend(frameon=False, loc="lower right", borderpad=0, labelspacing=0.2)
    c.set_title("(c) Pairs of arrays", loc="left", fontsize=23)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    for path in ("figures/stage6.png", "figures/stage6.pdf"):
        fig.savefig(ROOT / path, dpi=170)


if __name__ == "__main__":
    main()
