"""Results of Stage 5 in one figure: figures/results_<split>.{pdf,png}."""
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
CHOICES = [("D0", "environments $D_0$"), ("w1_degree", "degrees, $W_1$"), ("two_numbers", "two numbers"),
           ("GW", "GW"), ("generic pulse", "one generic pulse"), ("random source", "random source")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("calibration", "test"), default="test")
    split = parser.parse_args().split
    res = json.loads((ROOT / f"data/stage5/results_{split}.json").read_text())
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [0.95, 1, 1]})
    y = np.arange(len(CHOICES))[::-1]
    for turns, colour, mark in ((1, BLUE, "o"), (2, ORANGE, "s"), (3, GREEN, "^")):
        table = res[f"{turns}pi"]["one pulse"]["all sources, 0.05"]
        a.plot([100 * table[k]["served"] for k, _ in CHOICES], y, mark, color=colour, ms=13, clip_on=False,
               label=r"$\pi$" if turns == 1 else rf"${turns}\pi$")
    a.set(yticks=y, yticklabels=[n for _, n in CHOICES], xlim=(40, 101), ylim=(-1.35, len(y) - 0.4),
          xlabel="targets served as is (%)")
    a.grid(axis="y", color="#e4e4e4", lw=1)
    a.set_axisbelow(True)
    a.legend(frameon=False, loc="lower center", handletextpad=0.1, borderpad=0, ncol=3, columnspacing=1.2)
    a.set_title("(a) One stored pulse", loc="left", fontsize=23)

    ks = (1, 2, 3, 5, 10)
    lists = res["2pi"]["short list"]
    for key, name, colour, style in (("random", "random", GREY, ":"), ("two_numbers", "two numbers", ORANGE, "-."),
                                     ("fixed", "fixed list", GREEN, "--"), ("D0", "nearest by $D_0$", BLUE, "-")):
        b.plot(ks, [100 * lists[f"{k}, 0.05"][key]["mean_loss"] for k in ks], style, marker="o", ms=8, color=colour, lw=3, label=name)
    b.set(xticks=ks, ylim=(0, 8), xlabel="stored pulses tried on the target", ylabel="mean loss (%)")
    b.legend(frameon=False, loc="upper right", borderpad=0, labelspacing=0.2, handlelength=1.8)
    b.set_title(r"(b) A short list, $2\pi$", loc="left", fontsize=23)

    curves, n = res["2pi"]["progress"], 30
    for key, name, colour, style in (("random pulse", "random pulse", INK, ":"), ("random source", "random source", GREY, "-."),
                                     ("generic pulse", "generic pulse", GREEN, "--"), ("D0", "nearest by $D_0$", BLUE, "-")):
        c.plot(range(1, n + 1), 100 * np.array(curves[key][:n]), style, color=colour, lw=3, label=name)
    c.set(yscale="log", ylim=(0.1, 100), xlim=(1, n), xticks=(1, 10, 20, 30), yticks=(0.1, 1, 10, 100),
          yticklabels=("0.1", "1", "10", "100"), xlabel="evaluations on the target", ylabel="mean loss (%)")
    c.legend(frameon=False, loc="upper right", borderpad=0, labelspacing=0.1, handlelength=1.8, ncol=1, fontsize=19)
    c.set_title(r"(c) Then tuning, $2\pi$", loc="left", fontsize=23)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    paths = [f"figures/results_{split}.png", f"figures/results_{split}.pdf"]
    for path in paths:
        fig.savefig(ROOT / path, dpi=170)


if __name__ == "__main__":
    main()
