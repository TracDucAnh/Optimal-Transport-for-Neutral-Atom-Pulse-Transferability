"""Stage 4: does the distance predict the outcome?

  run_stage4.py                               calibration split; also writes frozen.json
  run_stage4.py --split test --open-test      the test split, ONCE, with frozen.json

Needs data/stage2/distances.npz and data/stage3/outcomes_*pi.jsonl.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import load  # noqa: E402
from atomarrays.evaluate import (CLASSES, DATA, PRECISION, TURNS, Split, auc_table, halves,  # noqa: E402
                                 rule_quality, spearman, threshold)
from atomarrays.transport import ABLATIONS, TRANSPORT  # noqa: E402

OUT = DATA / "stage4"
RULES = ("D0", "two_numbers", "w1_degree")
SIMPLE = ("two_numbers", "mean_degree", "nn_distance", "w1_degree", "w1_nn_distance", "w1_couplings")
MAIN = TRANSPORT + SIMPLE


def open_split(name):
    """The test split needs an explicit flag, and uses only what calibration has fixed."""
    frozen = json.loads((OUT / "frozen.json").read_text()) if name == "test" else None
    return Split(name, frozen and frozen["spreads"]), frozen


def guard(args):
    if args.split != "test":
        return
    log = OUT / "test_opened.json"
    if not args.open_test:
        sys.exit("The test split is to be opened once, with every choice frozen. Add --open-test if that is meant.")
    if not (OUT / "frozen.json").exists():
        sys.exit("Run the calibration split first: it writes frozen.json.")
    opened = json.loads(log.read_text()) if log.exists() else []
    if opened:
        print("WARNING: the test split has been opened before:", opened)
    log.write_text(json.dumps(opened + [f"{Path(sys.argv[0]).name} {time.strftime('%Y-%m-%d %H:%M:%S')}"]))


def one_duration(job):
    name, turns, tau = job
    split, frozen = open_split(name)
    every, loss = np.ones(split.alike.shape, bool), split.loss[turns]
    good, res = loss <= tau, {}
    res["reusable"] = {"all": float(good.mean()), "look-alike": float(good[split.alike].mean()),
                       "look-alike pairs": int(split.alike.sum())}
    res["auc"], res["difference"] = {}, {}
    for title, mask in (("all", every), ("look-alike", split.alike)):
        table, boot = auc_table(split, turns, tau, MAIN, mask)
        res["auc"][title] = table
        res["difference"][title] = {
            f"D0 - {b}": (table["D0"][0] - table[b][0], *np.nanpercentile(boot["D0"] - boot[b], [2.5, 97.5]))
            for b in ("two_numbers", "w1_degree", "GW", "FGW_0.5", "PFGW_0.9")}
        res["auc"][title + ", ablations"] = auc_table(split, turns, tau, ("D0", *ABLATIONS), mask, 300)[0]
    res["spearman"] = {s: spearman(split.signal[s].ravel(), loss.ravel()) for s in MAIN}
    by_class = {}
    for c in CLASSES:
        for side, member in (("target", (split.target_class == c)[:, None] & every),
                             ("source", split.source_class == c)):
            by_class[f"{side} {c}"] = {"reusable": float(good[member & every].mean()),
                                       **auc_table(split, turns, tau, RULES, member & every, 300)[0]}
    res["by_class"] = by_class
    big = (split.target_n == 14)[:, None] & every
    res["targets with 14 atoms"] = auc_table(split, turns, tau, RULES, big, 300)[0]

    # The rule "reuse if signal <= delta"
    res["rule"], res["curve"] = {}, {}
    for s in RULES:
        d = split.signal[s]
        if frozen:
            delta = frozen["delta"][f"{turns}pi_{tau}"][s]
            right, cover = rule_quality(d, good, delta)
            res["rule"][s] = {"delta": delta, "right": right, "coverage": cover}
        else:
            runs = []
            for fit, held in halves(every.shape, 200):
                runs.append(rule_quality(d[held], good[held], threshold(d[fit], good[fit])))
            right, cover = np.array(runs).T
            res["rule"][s] = {"delta": threshold(d.ravel(), good.ravel()), "right": float(np.nanmedian(right)),
                              "right_low": float(np.nanpercentile(right, 10)), "coverage": float(np.median(cover))}
        order = np.argsort(d.ravel(), kind="stable")
        wrong = np.cumsum(~good.ravel()[order]) / np.arange(1, d.size + 1)
        res["curve"][s] = wrong[(np.linspace(0.01, 1, 100) * d.size).astype(int) - 1].tolist()

    # Shapes never seen: delta from pairs without the class, tested on targets of the class
    left = {}
    for c in CLASSES:
        seen = (split.target_class != c)[:, None] & (split.source_class != c)
        new = (split.target_class == c)[:, None] & every
        delta = threshold(split.signal["D0"][seen], good[seen])
        left[c] = dict(zip(("right", "coverage"), rule_quality(split.signal["D0"][new], good[new], delta)))
    res["class left out"] = left

    if name == "test":                               # 100 pairs run in both directions
        rows = load(DATA / "stage3" / f"outcomes_{turns}pi.jsonl")
        one = {(p["source"], p["target"]): p["loss"] <= tau for p in rows if p["tuned"] != "reverse"}
        back = [(one[p["target"], p["source"]], p["loss"] <= tau) for p in rows if p["tuned"] == "reverse"]
        res["directions disagree"] = float(np.mean([a != b for a, b in back]))
    return f"{turns}pi_{tau}", res


def show(key, res):
    f = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"  # noqa: E731
    print(f"\n=== {key}: reusable {res['reusable']}")
    print(f"{'AUC':18s}{'all pairs':>20s}{'look-alikes':>20s}   Spearman")
    for s in MAIN:
        print(f"{s:18s}{f(res['auc']['all'][s]):>20s}{f(res['auc']['look-alike'][s]):>20s}   {res['spearman'][s]:.2f}")
    for s in ABLATIONS:
        print(f"{s:18s}{f(res['auc']['all, ablations'][s]):>20s}{f(res['auc']['look-alike, ablations'][s]):>20s}")
    for title, d in res["difference"].items():
        print(f"{title}:", "; ".join(f"{k} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for k, v in d.items()))
    print("rule:", {s: {k: round(v, 2) for k, v in r.items()} for s, r in res["rule"].items()})
    print("class left out:", {c: (round(r["right"], 2), round(r["coverage"], 2))
                              for c, r in res["class left out"].items()})
    print("by class, D0 / two numbers / W1 degree:",
          {c: [round(r["reusable"], 2)] + [round(r[s][0], 2) for s in RULES] for c, r in res["by_class"].items()})
    print("14 atoms:", {s: f(v) for s, v in res["targets with 14 atoms"].items()}, res.get("directions disagree", ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("calibration", "test"), default="calibration")
    p.add_argument("--open-test", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    guard(args)
    with Pool(6) as pool:
        results = dict(pool.map(one_duration, [(args.split, t, tau) for tau in (0.05, 0.02) for t in TURNS], 1))
    (OUT / f"results_{args.split}.json").write_text(json.dumps(results, indent=1))
    if args.split == "calibration":
        frozen = {"spreads": Split("calibration").spreads, "precision": PRECISION,
                  "delta": {k: {s: r["rule"][s]["delta"] for s in RULES} for k, r in results.items()}}
        old = OUT / "frozen.json"
        if (OUT / "test_opened.json").exists() and old.exists() and json.loads(old.read_text()) != frozen:
            sys.exit("frozen.json would change although the test split has been opened. Nothing written.")
        old.write_text(json.dumps(frozen, indent=1))
    for key, res in results.items():
        show(key, res)
