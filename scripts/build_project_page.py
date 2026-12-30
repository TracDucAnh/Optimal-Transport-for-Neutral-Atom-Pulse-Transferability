"""Build project_page/index.html, one file that works offline, from project_page/src and the stored data. Uploads nothing."""
import base64
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA, SRC = ROOT / "data", ROOT / "project_page" / "src"
TURNS = (1, 2, 3)


def demo_data(check=False):
    """All 600 arrays (400 of Stage 1, 200 further targets): each is a possible target, and all others are its library.

    loss holds 1e4 x the loss of every pulse on every array as 16-bit integers, [duration][target][source]. With check,
    also the stored D0 and GW of the test half, which test_core.js compares with.
    """
    old, new = ({r["id"]: r for r in map(json.loads, open(DATA / d / "arrays.jsonl"))} for d in (".", "fresh"))
    records = old | new
    c = np.load(DATA / "stream" / "cross.npz")
    ids = [str(i) for i in c["ids"]]
    pulse, ref = {}, {}
    for k, i in enumerate(ids):
        for t in TURNS:
            if i in new:
                o = np.load(DATA / "fresh" / "runs" / f"{t}pi_{i}.npz")
                score, best, other = o["opt_score"], o["opt_pulse"], [*o["reuse"], *o["tuned_score"]]
            else:
                o = np.load(DATA / "stage3" / f"{t}pi" / f"opt_{i}.npz")
                score, best = o["score"], o["pulse"]
                more = DATA / "stage3" / f"{t}pi" / f"transfer_{i}.npz"
                other = list(np.load(more)["score"]) if more.exists() else []
            pulse[i, t] = [round(float(x), 5) for x in best[score.argmax()]]
            ref[k, t] = float(max([score.max(), *other]))
    best = np.array([[ref[k, t] for t in TURNS] for k in range(len(ids))])
    loss = 1 - c["score"].transpose(1, 0, 2) / best.T[:, :, None]                # duration x target x source
    packed = base64.b64encode(np.round(1e4 * loss).astype("<i2").tobytes()).decode()
    z = np.load(DATA / "stage2" / "distances.npz")
    fixed = json.loads((DATA / "stage5" / "frozen5.json").read_text())
    out = {"arrays": [{"id": i, "f": records[i]["family"], "c": records[i]["class"], "p": records[i]["positions"],
                       "u": [pulse[i, t] for t in TURNS], "r": [round(ref[k, t], 6) for t in TURNS]} for k, i in enumerate(ids)],
           "loss": packed, "fixed": [[ids.index(i) for i in fixed[str(t)][:4]] for t in TURNS],      # one spare: the target itself is left out
           "spreads": json.loads((DATA / "stage4" / "frozen.json").read_text())["spreads"]}
    if check:
        out["test"] = {**{k: [ids.index(str(i)) for i in z[f"test/{k}"]] for k in ("targets", "sources")},
                       "d0": np.round(z["test/D0"], 5).tolist(), "gw": np.round(z["test/GW"], 6).tolist(),
                       "fgw": np.round(z["test/FGW_0.5"], 6).tolist()}
    return out


def result_data():
    """Numbers of the results section, from the files behind the figures of the paper."""
    plotted = ROOT / "short_paper" / "results" / "plotted"
    rows = lambda n: list(csv.DictReader(open(plotted / n)))  # noqa: E731
    return {"main": rows("table1_main.csv"), "diffs": rows("fig5_differences.csv"), "effort": rows("table3_tuning.csv"), "limits": rows("fig7_limits.csv")}


def main():
    page = (SRC / "page.html").read_text()
    image = base64.b64encode((ROOT / "short_paper" / "figures" / "transport.png").read_bytes()).decode()
    parts = {"/*STYLE*/": (SRC / "style.css").read_text(), "/*CORE*/": (SRC / "core.js").read_text(), "/*DEMO*/": (SRC / "demo.js").read_text(),
             "/*DATA*/": json.dumps(demo_data(), separators=(",", ":")), "/*RESULTS*/": json.dumps(result_data(), separators=(",", ":")),
             "/*SHOTS*/": (DATA / "stage6" / "demo_shots.json").read_text(), "/*MEASURED*/": (SRC / "measured.js").read_text(),
             "@TRANSPORT@": f"data:image/png;base64,{image}"}
    for mark, text in parts.items():
        assert page.count(mark) == 1, mark
        page = page.replace(mark, text)
    out = ROOT / "project_page" / "index.html"
    out.write_text(page)
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    if sys.argv[1:] == ["--data"]:
        print(json.dumps(demo_data(check=True)))
    else:
        main()
