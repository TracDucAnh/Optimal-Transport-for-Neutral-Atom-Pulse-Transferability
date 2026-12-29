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


def demo_data():
    """The 100 targets and 100 stored arrays of the test half, and the pulses of the fixed list (exploration half)."""
    records = {r["id"]: r for r in map(json.loads, open(DATA / "arrays.jsonl"))}
    z = np.load(DATA / "stage2" / "distances.npz")
    targets, sources = ([str(i) for i in z[f"test/{k}"]] for k in ("targets", "sources"))
    gw, d0 = z["test/GW"], z["test/D0"]
    fixed = {t: v[:3] for t, v in json.loads((DATA / "stage5" / "frozen5.json").read_text()).items()}
    extra = sorted({i for v in fixed.values() for i in v})
    pulse, ref = {}, {}
    for t in TURNS:
        for i in (*targets, *sources, *extra):
            o = np.load(DATA / "stage3" / f"{t}pi" / f"opt_{i}.npz")
            pulse[i, t] = [round(float(x), 5) for x in o["pulse"][o["score"].argmax()]]
            if i in targets:
                ref[i, t] = max(o["score"].max(), np.load(DATA / "stage3" / f"{t}pi" / f"transfer_{i}.npz")["score"].max())
    c = np.load(DATA / "stream" / "cross.npz")
    at, score = {str(i): k for k, i in enumerate(c["ids"])}, c["score"]
    loss = [[[round(float(1 - score[at[b], t - 1, at[a]] / ref[b, t]), 4) for a in (*sources, *extra)] for b in targets] for t in TURNS]
    entry = lambda i: {"id": i, "f": records[i]["family"], "c": records[i]["class"], "p": records[i]["positions"],  # noqa: E731
                       "u": [pulse[i, t] for t in TURNS], **({"r": [round(float(ref[i, t]), 6) for t in TURNS]} if i in targets else {})}
    return {"targets": [entry(i) for i in targets], "sources": [entry(i) for i in (*sources, *extra)], "library": len(sources), "loss": loss,
            "fixed": [[(*sources, *extra).index(i) for i in fixed[str(t)]] for t in TURNS],
            "gw": np.round(gw, 6).tolist(), "d0": np.round(d0, 5).tolist(),
            "spreads": json.loads((DATA / "stage4" / "frozen.json").read_text())["spreads"]}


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
             "@TRANSPORT@": f"data:image/png;base64,{image}"}
    for mark, text in parts.items():
        assert page.count(mark) == 1, mark
        page = page.replace(mark, text)
    out = ROOT / "project_page" / "index.html"
    out.write_text(page)
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    if sys.argv[1:] == ["--data"]:
        print(json.dumps(demo_data()))
    else:
        main()
