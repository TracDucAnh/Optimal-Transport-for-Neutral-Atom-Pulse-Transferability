"""Stage 5: which stored pulse should a new array get, and what does a good choice save?

  run_stage5.py                               calibration split; writes frozen5.json
  run_stage5.py --split test --open-test      the test split, ONCE, with the frozen numbers

1. one pulse: the nearest source by D0, against other choosers and one generic pulse
2. a short list: try the first k candidates on the target and keep the best
3. choose, then tune: evaluations until the target is reached, and failures
Tuning runs that Stage 3 does not hold are simulated once and kept in data/stage5/tune.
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
from atomarrays import choose  # noqa: E402
from atomarrays.dataset import load  # noqa: E402
from atomarrays.evaluate import DATA, TURNS  # noqa: E402
from atomarrays.outcomes import STARTS  # noqa: E402
from atomarrays.simulate import Simulator  # noqa: E402
from scripts.run_stage4 import OUT as STAGE4, guard, open_split  # noqa: E402

OUT = DATA / "stage5"
RECORDS = {r["id"]: r for r in load(DATA / "arrays.jsonl")}
SHORT, DRAWS, CURVE = (1, 2, 3, 5, 10), 3, 60
# start of the tuning run -> (chooser, candidates tried first)
STARTS_FROM = {"D0": ("D0", 1), "two_numbers": ("two_numbers", 1), "w1_degree": ("w1_degree", 1), "GW": ("GW", 1),
               "generic pulse": ("fixed", 1), "random source": ("random", 1),
               "D0, best of 3": ("D0", 3), "D0, best of 5": ("D0", 5), "fixed list, best of 3": ("fixed", 3),
               "fixed list, best of 5": ("fixed", 5), "generic + D0, best of 5": ("generic + D0", 5)}


def best_pulse(name, turns):
    z = np.load(DATA / "stage3" / f"{turns}pi" / f"opt_{name}.npz")
    return z["pulse"][z["score"].argmax()]


def one_score(job):
    target, turns, sources = job
    sim = Simulator(RECORDS[target]["positions"], turns * np.pi)
    return [sim.score(best_pulse(s, turns)) for s in sources]


def tune_job(job):
    """Tuning runs on one target from the pulses of these sources: {source: trace}."""
    target, turns, wanted, order = job
    old = np.load(DATA / "stage3" / f"{turns}pi" / f"transfer_{target}.npz")
    have = {order[k]: t for k, t in zip(old["tuned"], old["trace"])}
    path = OUT / "tune" / f"{turns}pi_{target}.npz"
    new = dict(np.load(path)) if path.exists() else {}
    missing = [s for s in wanted if s not in have and s not in new]
    if missing:
        sim = Simulator(RECORDS[target]["positions"], turns * np.pi)
        new.update({s: sim.optimise(best_pulse(s, turns))[2] for s in missing})
        np.savez(path, **new)
    return {s: have.get(s, new.get(s)) for s in wanted}


def libraries(split):
    of = lambda ids, k: np.array([RECORDS[i][k] or i for i in ids])  # noqa: E731
    differ = lambda k: of(split.targets, k)[:, None] != of(split.sources, k)  # noqa: E731
    return {"all sources": None, "no relative, no D0 < 0.3": (split.signal["D0"] >= 0.3) & differ("parent"),
            "other families": differ("family") & differ("parent"), "other classes": differ("class")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("calibration", "test"), default="calibration")
    p.add_argument("--open-test", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    guard(args)
    (OUT / "tune").mkdir(parents=True, exist_ok=True)
    split, _ = open_split(args.split)
    frozen = json.loads((OUT / "frozen5.json").read_text()) if args.split == "test" else None
    results, fixed_names, start = {}, {}, time.time()
    with Pool(args.workers) as pool:
        for turns in TURNS:
            rows = load(DATA / "stage3" / f"outcomes_{turns}pi.jsonl")
            reference = {r["target"]: r["reference"] for r in rows if r["split"] == args.split and r["tuned"] != "reverse"}
            order = {}
            for r in rows:                           # the order in which transfer files were written
                order.setdefault(r["target"], []).append(r["source"])
            ref = np.array([reference[t] for t in split.targets])
            loss, names = split.loss[turns], list(split.sources)
            # Candidates. On the test split the fixed list comes from calibration, as extra columns.
            if frozen:
                fixed_names[turns] = frozen[str(turns)]
                jobs = [(t, turns, fixed_names[turns]) for t in split.targets]
                loss = np.hstack([loss, 1 - np.array(pool.map(one_score, jobs, 1)) / ref[:, None]])
                names += fixed_names[turns]
                fixed = np.tile(np.arange(len(split.sources), len(names)), (len(ref), 1))
            else:
                fixed_names[turns] = [names[k] for k in choose.fixed_list(loss)]
                fixed = choose.fixed_list_left_out(loss)
            lists = {s: choose.nearest(split.signal[s]) for s in choose.SIGNAL_CHOOSERS}
            lists |= {"fixed": fixed, "generic + D0": choose.with_generic(lists["D0"], fixed)}
            shuffled = choose.random_lists(split.alike.shape, 50)
            res = {"one pulse": {}, "short list": {}, "tune": {}, "progress": {}}
            results[f"{turns}pi"] = res

            for tau in (0.05, 0.02):
                for title, allowed in libraries(split).items():
                    got = {s: choose.best_of(loss, choose.nearest(split.signal[s], allowed), 1)
                           for s in choose.SIGNAL_CHOOSERS}
                    got["generic pulse"] = choose.best_of(loss, fixed, 1)
                    table = choose.compare(got, tau)
                    pool_ = loss[:, :len(split.sources)][allowed if allowed is not None else np.ones(split.alike.shape, bool)]
                    table["random source"] = {"mean_loss": float(pool_.mean()), "served": float((pool_ <= tau).mean())}
                    res["one pulse"][f"{title}, {tau}"] = table
                for k in SHORT:
                    got = {s: choose.best_of(loss, v, k) for s, v in lists.items()}
                    table = choose.compare(got, tau)
                    r = np.array([choose.best_of(loss, v, k) for v in shuffled])
                    table["random"] = {"mean_loss": float(r.mean()), "served": float((r <= tau).mean())}
                    res["short list"][f"{k}, {tau}"] = table
            res["library size"] = choose.library_curve(split.loss[turns], split.signal, 0.05)

            # Choose, then tune from the best candidate
            plans = {}
            for title, (chooser, k) in STARTS_FROM.items():
                for table in (shuffled[:DRAWS] if chooser == "random" else [lists[chooser]]):
                    plans.setdefault(title, []).append(table[:, :k])
            wanted = [sorted({names[c[i][np.argmin(loss[i, c[i]])]] for v in plans.values() for c in v})
                      for i in range(len(ref))]
            jobs = [(t, turns, w, order[t]) for t, w in zip(split.targets, wanted)]
            busy = sorted(range(len(jobs)), key=lambda i: -split.target_n[i])
            runs = dict(zip(busy, pool.map(tune_job, [jobs[i] for i in busy], 1)))
            curves = {}
            for title, tables in plans.items():
                curves[title] = []
                for i in range(len(ref)):
                    for c in tables:
                        tried = (1 - loss[i, c[i]])
                        trace = runs[i][names[c[i][tried.argmax()]]] / ref[i]
                        curves[title].append(choose.progress(tried, trace))
            curves["random pulse"] = []
            for i, t in enumerate(split.targets):
                for trace in np.load(DATA / "stage3" / f"{turns}pi" / f"opt_{t}.npz")["trace"][:STARTS]:
                    curves["random pulse"].append(choose.progress([trace[0] / ref[i]], trace / ref[i]))
            per_target = {}
            for title, c in curves.items():
                best = np.array([b for b, _ in c])
                res["progress"][title] = (1 - best[:, :CURVE]).mean(0).tolist()
                out = {}
                for tau in (0.05, 0.02):
                    spent, ok = np.array([choose.cost(b, n, 1 - tau) for b, n in c]).T
                    per_target[title, tau] = spent.reshape(len(ref), -1).mean(1)
                    out[str(tau)] = {"evaluations": float(spent.mean()), "failed": float(1 - ok.mean())}
                for n in (5, 10, 20):
                    out[f"loss after {n}"] = float(1 - best[:, n - 1].mean())
                out["final loss"] = float(1 - best[:, -1].mean())
                res["tune"][title] = out
            draw = np.random.default_rng(0).integers(len(ref), size=(5000, len(ref)))
            for (title, tau), x in per_target.items():
                extra = x - per_target["D0", tau]
                res["tune"][title][str(tau)]["extra_evaluations_vs_D0"] = [
                    float(extra.mean()), *np.percentile(extra[draw].mean(1), [2.5, 97.5])]
            print(f"{turns} pi done, {(time.time() - start) / 60:.1f} min", flush=True)
    (OUT / f"results_{args.split}.json").write_text(json.dumps(results, indent=1))
    if args.split == "calibration":
        if (STAGE4 / "test_opened.json").exists():
            sys.exit("The test split has been opened: frozen5.json is left as it was.")
        (OUT / "frozen5.json").write_text(json.dumps(fixed_names, indent=1))
    show(results)


def show(results):
    ci = lambda v, f=1: f"{f * v[0]:+.2f} [{f * v[1]:+.2f}, {f * v[2]:+.2f}]"  # noqa: E731
    for key, res in results.items():
        print(f"\n======== {key}")
        for part in ("one pulse", "short list"):
            for title, table in res[part].items():
                print(f"{part}: {title}")
                for s, v in table.items():
                    e = v.get("extra_loss_vs_D0")
                    print(f"    {s:16s}{100 * v['mean_loss']:6.2f}% {100 * v['served']:4.0f}%  {ci(e, 100) if e else ''}")
        print("tune: evaluations and failures at 5% | at 2% | loss after 5, 10, 20, end | extra evaluations at 5%, 2%")
        for s, v in res["tune"].items():
            a, b = v["0.05"], v["0.02"]
            print(f"    {s:26s}{a['evaluations']:6.1f} {100 * a['failed']:4.0f}% | {b['evaluations']:6.1f} {100 * b['failed']:4.0f}% | "
                  + " ".join(f"{100 * v[k]:5.2f}" for k in ("loss after 5", "loss after 10", "loss after 20", "final loss"))
                  + f" | {ci(a['extra_evaluations_vs_D0'])}  {ci(b['extra_evaluations_vs_D0'])}")
        print("library size:", res["library size"])


if __name__ == "__main__":
    main()
