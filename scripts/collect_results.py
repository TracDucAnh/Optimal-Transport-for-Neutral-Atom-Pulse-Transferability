"""Gather every result behind short_paper/ in one folder, short_paper/results/.

raw/          exact copies of the result files under data/, as the runs wrote them
per_target/   the losses behind the summaries, one line per pair or per target (CSV)
MANIFEST.csv  copy, original, SHA-256 of both
crosscheck.csv  mean loss and share served, recomputed from per_target/ and compared with raw/
"""
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays import choose, dataset  # noqa: E402
from atomarrays.evaluate import DATA, TURNS, Split  # noqa: E402
from scripts import run_fresh  # noqa: E402

OUT = ROOT / "short_paper" / "results"
RAW = {"1_simulation": ["arrays.jsonl", "stage3/solver_check.json"],
       "2_ranking": ["stage4/results_calibration.json", "stage4/results_test.json", "stage4/test.log", "stage4/extra_calibration.json",
                     "stage4/frozen.json", "stage4/test_opened.json", "stage4/frozen_before_test.sha256"],
       "3_choice": ["stage5/results_calibration.json", "stage5/results_test.json", "stage5/test.log", "stage5/frozen5.json",
                    "stage5/large_calibration.json", "stage5/large.log", "stage5/locality_cost.json"],
       "3_choice_fgw": ["fgw/results.json"],
       "4_further_targets": ["fresh/results.json", "fresh/checks.json", "fresh/judge.log", "fresh/frozen.json", "fresh/frozen_before_outcomes.sha256"],
       "5_measured_data": ["stage6/results_choosing.json", "stage6/results_locked.json", "stage6/locked.log", "stage6/reach_check.json", "stage6/model_check.json", "stage6/frozen_before_locked.sha256"],
       "6_growing_library": ["stream/explore.json", "stream/explore.log"]}
SIGNALS = ("D0", "w1_degree", "two_numbers", "GW")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, head, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


def num(x):
    return f"{x:.8g}"


def main():
    manifest = []
    for folder, names in RAW.items():
        (OUT / "raw" / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            old, new = DATA / name, OUT / "raw" / folder / Path(name).name
            shutil.copyfile(old, new)
            assert sha(old) == sha(new)
            manifest.append([new.relative_to(OUT), old.relative_to(ROOT), sha(new)])
    table(OUT / "MANIFEST.csv", ["copy", "original", "sha256 of both"], manifest)

    read = lambda p: json.loads((DATA / p).read_text())  # noqa: E731
    head = ["target", "source", *SIGNALS, "loss_pi", "loss_2pi", "loss_3pi"]
    check, chosen = [], []

    def judge(name, t, lists, loss, targets, sources, raw, library=""):
        """Losses of the first 10 candidates of every method, one line per target."""
        got = {}
        for s, v in lists.items():
            for i, target in enumerate(targets):
                chosen.append([name, library, f"{t}pi", target, s, " ".join(sources[c] for c in v[i]), *(num(loss[i, c]) for c in v[i])])
            got[s] = {k: choose.best_of(loss, v, k) for k in (1, 2, 3, 5, 10)}
        return got

    def compare(name, t, got, raw_of):
        for s, by_k in got.items():
            for k, v in by_k.items():
                mean, served = raw_of(k, s)
                check.append([name, f"{t}pi", s, k, num(v.mean()), num(mean), num((v <= .05).mean()), num(served)])
                assert abs(v.mean() - mean) < 1e-6 and abs((v <= .05).mean() - served) < 1e-9, check[-1]

    # Best pulse of every array, and what its optimisation took
    rows, summary = [], {}
    for t in TURNS:
        ref = {r["target"]: r["reference"] for r in dataset.load(DATA / "stage3" / f"outcomes_{t}pi.jsonl") if r["tuned"] != "reverse"}
        got = []
        for r in dataset.load(DATA / "arrays.jsonl"):
            z = np.load(DATA / "stage3" / f"{t}pi" / f"opt_{r['id']}.npz")
            k, top = z["score"].argmax(), z["score"].max()
            got.append((len(z["score"]) > 16, int((z["score"] >= .99 * top).sum()), int(np.isfinite(z["trace"]).sum()), ref.get(r["id"], top) / top - 1))
            rows.append([r["id"], r["split"], r["role"], f"{t}pi", num(top), num(ref.get(r["id"], top)), len(z["score"]), *got[-1][1:3], *map(num, z["pulse"][k])])
        more, agree, spent, gain = map(np.array, zip(*got))
        summary[f"{t}pi"] = {"arrays with 32 more starts": int(more.sum()), "fewest runs within 1% of the best": int(agree.min()), "evaluations": int(spent.sum()),
                             "targets whose reference rose by more than 0.1%": int((gain > 1e-3).sum()), "largest rise": float(gain.max())}
    table(OUT / "per_target" / "pulses.csv", ["array", "half", "role", "duration", "best score from random starts", "reference score", "random starts",
                                              "runs within 1% of the best", "evaluations", *(f"Omega_{k}" for k in range(1, 5)), *(f"Delta_{k}" for k in range(1, 6))], rows)
    (OUT / "per_target" / "optimisation_summary.json").write_text(json.dumps(summary, indent=1))

    # Test half: 100 targets x 100 sources; the generic pulse and the fixed list come from the exploration half
    S = Split("test", read("stage4/frozen.json")["spreads"])
    table(OUT / "per_target" / "pairs_test.csv", head,
          ([a, b, *(num(S.signal[s][i, j]) for s in SIGNALS), *(num(S.loss[t][i, j]) for t in TURNS)]
           for i, a in enumerate(S.targets) for j, b in enumerate(S.sources)))
    z, res = np.load(DATA / "stream" / "cross.npz"), read("stage5/results_test.json")
    at = {n: k for k, n in enumerate(z["ids"])}
    for t in TURNS:
        ref = {r["target"]: r["reference"] for r in dataset.load(DATA / "stage3" / f"outcomes_{t}pi.jsonl") if r["split"] == "test" and r["tuned"] != "reverse"}
        names = read("stage5/frozen5.json")[str(t)]
        extra = 1 - np.array([[z["score"][at[a], t - 1, at[b]] / ref[a] for b in names] for a in S.targets])
        loss = np.hstack([S.loss[t], extra])
        lists = {s: choose.nearest(S.signal[s]) for s in SIGNALS} | {"fixed": np.tile(np.arange(100, 110), (100, 1))}
        got = judge("test", t, lists, loss, S.targets, [*S.sources, *names], res)
        tab = res[f"{t}pi"]["short list"]
        compare("test", t, got, lambda k, s: (tab[f"{k}, 0.05"][s]["mean_loss"], tab[f"{k}, 0.05"][s]["served"]))

    # Further targets: 200 targets x both libraries of 100 sources
    signal, frozen, res = run_fresh.load_signals(), read("fresh/frozen.json"), read("fresh/results.json")
    records, sources = dataset.load(DATA / "fresh" / "arrays.jsonl"), [r["id"] for r in run_fresh.SOURCES]
    ids, losses = [r["id"] for r in records], {}
    for t in TURNS:
        runs = [np.load(DATA / "fresh" / "runs" / f"{t}pi_{i}.npz") for i in ids]
        ref = np.array([max(x["opt_score"].max(), x["tuned_score"].max(), x["reuse"].max()) for x in runs])
        losses[t] = 1 - np.array([x["reuse"] for x in runs]) / ref[:, None]
        both = [judge("further", t, run_fresh.lists(signal, frozen, t, lib), losses[t], ids, sources, res, lib) for lib in run_fresh.LIBRARIES]
        got = {s: {k: np.array([b[s][k] for b in both]) for k in both[0][s]} for s in both[0]}
        compare("further", t, got, lambda k, s: (res[f"{t}pi"][f"best of {k}"][s]["mean_loss"], res[f"{t}pi"][f"best of {k}"][s]["served_5"]))
    table(OUT / "per_target" / "pairs_further.csv", head,
          ([a, b, *(num(signal[s][i, j]) for s in SIGNALS), *(num(losses[t][i, j]) for t in TURNS)]
           for i, a in enumerate(ids) for j, b in enumerate(sources)))
    table(OUT / "per_target" / "chosen.csv", ["set", "library", "duration", "target", "method", "sources in order", *(f"loss_{k}" for k in range(1, 11))], chosen)
    table(OUT / "crosscheck.csv", ["set", "duration", "method", "pulses tried", "mean loss, recomputed", "mean loss, raw file",
                                   "served, recomputed", "served, raw file"], check)
    print(len(manifest), "files copied;", len(check), "means recomputed from the single losses, all equal to the result files")


if __name__ == "__main__":
    main()
