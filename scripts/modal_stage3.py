"""Stage 3 on Modal CPUs. Everything runs and is stored there, so this computer can be off.

  modal deploy scripts/modal_stage3.py              once, and after every code change
  modal run scripts/modal_stage3.py::submit         start, or resume after a stop
  modal run scripts/modal_stage3.py::fetch          progress, and download to data/stage3
  modal run scripts/modal_stage3.py::bench          speed of one CPU
"""
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1] if HERE.parent.name == "scripts" else Path("/root")
sys.path.insert(0, str(ROOT))
CPU, MEMORY_MB = 0.5, 512                       # one busy thread is half a physical core
# The first run was billed twice what CPU alone predicts, so count the limit, 2 * CPU.
PRICE = (2 * CPU * 0.0473 + MEMORY_MB / 1024 * 0.008) / 3600        # dollars per container second

image = (modal.Image.debian_slim(python_version="3.12").apt_install("clang")
         .pip_install("numpy", "scipy", "pot")
         .add_local_dir(ROOT / "atomarrays", "/root/atomarrays", ignore=["*.so", "*.tmp", "__pycache__"])
         .add_local_file(ROOT / "scripts" / "run_stage3.py", "/root/scripts/run_stage3.py")
         .add_local_file(ROOT / "scripts" / "__init__.py", "/root/scripts/__init__.py")
         .add_local_file(ROOT / "data" / "arrays.jsonl", "/root/data/arrays.jsonl"))
app = modal.App("neutral-atom-stage3", image=image)
volume = modal.Volume.from_name("neutral-atom-stage3", create_if_missing=True)
limits = dict(cpu=(CPU, CPU * 2), memory=MEMORY_MB, timeout=3 * 3600, scaledown_window=5, retries=1)


@app.function(**limits)
def speed(n):
    import numpy as np
    from atomarrays.simulate import Simulator, random_pulse
    pos = 0.8 * np.array([(k % 4, k // 4) for k in range(n)], float)
    sim, rng = Simulator(pos, np.pi), np.random.default_rng(0)
    out = []
    for _ in range(3):
        t = time.time()
        for _ in range(30):
            sim.score_and_gradient(random_pulse(rng))
        out.append((time.time() - t) / 30 * 1000)
    return n, out


@app.function(max_containers=95, **limits)
def job(kind, name, record, turns, pulses, tune):
    import numpy as np
    from atomarrays import outcomes
    t = time.time()
    data = outcomes.optimise_array(record, turns) if kind == "opt" else outcomes.transfer(record, turns, pulses, tune)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **data)
    return kind, name, turns, buffer.getvalue(), time.time() - t


@app.local_entrypoint()
def bench():
    for n, ms in speed.map([12, 14, 14, 14]):
        print(n, "atoms, ms per evaluation at pi:", [round(x, 1) for x in ms])


@app.function(cpu=0.5, memory=1024, timeout=12 * 3600, retries=3, volumes={"/results": volume}, max_containers=1)
def driver(records, pairs, turns, budget, spent):
    """Runs on Modal: hands out the jobs and keeps the results, with no computer attached."""
    from scripts.run_stage3 import best_pulse
    out, by_id, by_target = Path("/results"), {r["id"]: r for r in records}, {}
    for q in pairs:
        by_target.setdefault(q["target"], []).append(q)
    volume.reload()
    state = out / "progress.json"
    if state.exists():                          # a restarted driver keeps the earlier cost
        spent = max(spent, json.loads(state.read_text())["spent"])
    began = time.time()

    def report(status, **more):
        cost = spent + (time.time() - began) * PRICE
        state.write_text(json.dumps({"status": status, "spent": round(cost, 3), "time": time.time(), **more}))
        volume.commit()
        print(status, more, f"about ${cost:.2f}", flush=True)
        return cost

    for t in turns:
        (out / f"{t}pi").mkdir(exist_ok=True)
    for kind in ("opt", "transfer"):
        jobs = []
        for t in turns:
            for n in by_id if kind == "opt" else by_target:
                if (out / f"{t}pi" / f"{kind}_{n}.npz").exists():
                    continue
                mine = by_target.get(n, []) if kind == "transfer" else []
                jobs.append((kind, n, by_id[n], t, [best_pulse(out / f"{t}pi", q["source"]) for q in mine],
                             [bool(q["tuned"]) for q in mine]))
        jobs.sort(key=lambda j: -j[2]["n"] - 0.5 * j[3])
        report("running", stage=kind, done=0, of=len(jobs))
        last = time.time()
        for k, (_, n, t, blob, seconds) in enumerate(job.starmap(jobs, order_outputs=False), 1):
            path = out / f"{t}pi" / f"{kind}_{n}.npz"
            path.with_suffix(".part").write_bytes(blob)
            os.replace(path.with_suffix(".part"), path)
            spent += seconds * PRICE
            if time.time() - last > 30 or k == len(jobs):
                last = time.time()
                if report("running", stage=kind, done=k, of=len(jobs)) > budget:
                    report("stopped at budget", stage=kind, done=k, of=len(jobs))
                    return
    report("finished")


@app.local_entrypoint()
def submit(turns: str = "1,2,3", budget: float = 2.5, spent: float = 0.0):
    """Start the deployed driver. Finished files on the volume are skipped."""
    from scripts.run_stage3 import RECORDS
    from atomarrays import outcomes
    pair_file = ROOT / "data" / "stage3" / "pairs.json"
    if not pair_file.exists():
        pair_file.parent.mkdir(parents=True, exist_ok=True)
        pair_file.write_text(json.dumps(outcomes.choose_pairs(list(RECORDS.values()))))
    pairs = json.loads(pair_file.read_text())
    call = modal.Function.from_name(app.name, "driver").spawn(
        list(RECORDS.values()), pairs, [int(t) for t in turns.split(",")], budget, spent)
    (ROOT / "data" / "stage3" / "modal_call.txt").write_text(call.object_id + "\n")
    print("submitted", call.object_id)


@app.local_entrypoint()
def fetch(turns: str = "1,2,3"):
    """Download what the volume holds; label the pairs once everything is there."""
    from scripts.run_stage3 import assemble
    out, todo, by_target = ROOT / "data" / "stage3", [], {}
    state = json.loads(b"".join(volume.read_file("progress.json")))
    print(state, f"{(time.time() - state['time']) / 60:.1f} min ago")
    for t in turns.split(","):
        (out / f"{t}pi").mkdir(parents=True, exist_ok=True)
        todo += [e for e in volume.listdir(f"{t}pi") if e.path.endswith(".npz") and not (
            (out / e.path).exists() and (out / e.path).stat().st_size == e.size)]

    def download(entry):
        path = out / entry.path
        path.with_suffix(".part").write_bytes(b"".join(volume.read_file(entry.path)))
        os.replace(path.with_suffix(".part"), path)
    with ThreadPoolExecutor(16) as threads:
        list(threads.map(download, todo))
    print(len(todo), "files downloaded", flush=True)
    if state["status"] != "finished":
        return
    for q in json.loads((out / "pairs.json").read_text()):
        by_target.setdefault(q["target"], []).append(q)
    for t in turns.split(","):
        assemble(out / f"{t}pi", int(t), by_target)
