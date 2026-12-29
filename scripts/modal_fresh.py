"""Simulate the new targets on Modal CPUs. Everything runs and is stored there, so this computer can be off.

  modal deploy scripts/modal_fresh.py               once, and after every code change
  modal run scripts/modal_fresh.py::submit          start or resume; --limit 6 for a trial
  modal run scripts/modal_fresh.py::fetch           progress, and download to data/fresh/runs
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
CPU, MEMORY_MB = 0.5, 512
PRICE = (2 * CPU * 0.0473 + MEMORY_MB / 1024 * 0.008) / 3600        # as billed in Stage 3

image = (modal.Image.debian_slim(python_version="3.12").apt_install("clang").pip_install("numpy", "scipy", "pot")
         .add_local_dir(ROOT / "atomarrays", "/root/atomarrays", ignore=["*.so", "*.tmp", "__pycache__"]))
app = modal.App("neutral-atom-fresh", image=image)
volume = modal.Volume.from_name("neutral-atom-fresh", create_if_missing=True)


@app.function(cpu=(CPU, 2 * CPU), memory=MEMORY_MB, timeout=3600, scaledown_window=5, retries=1, max_containers=95)
def job(record, turns, pulses, tuned):
    import numpy as np
    from atomarrays.fresh import simulate
    start, buffer = time.time(), io.BytesIO()
    np.savez_compressed(buffer, **simulate(record, turns, pulses, tuned))
    return record["id"], turns, buffer.getvalue(), time.time() - start


@app.function(cpu=0.5, memory=1024, timeout=4 * 3600, retries=3, volumes={"/results": volume}, max_containers=1)
def driver(todo, stored, budget):
    """Hands out the jobs and keeps the results, with no computer attached."""
    out = Path("/results")
    volume.reload()
    state, began = out / "progress.json", time.time()
    spent = json.loads(state.read_text())["spent"] if state.exists() else 0.0   # earlier runs count too
    left = [(r, t, stored[t], c) for r, t, c in todo if not (out / f"{t}pi_{r['id']}.npz").exists()]
    left.sort(key=lambda j: -j[0]["n"] - 0.5 * j[1])

    def report(status, done):
        cost = spent + (time.time() - began) * PRICE
        state.write_text(json.dumps({"status": status, "done": done, "of": len(left), "spent": round(cost, 3),
                                     "time": time.time()}))
        volume.commit()
        print(status, done, len(left), f"about ${cost:.2f}", flush=True)
        return cost

    report("running", 0)
    last = time.time()
    for k, (name, t, blob, seconds) in enumerate(job.starmap(left, order_outputs=False), 1):
        path = out / f"{t}pi_{name}.npz"
        path.with_suffix(".part").write_bytes(blob)
        os.replace(path.with_suffix(".part"), path)
        spent += seconds * PRICE
        if time.time() - last > 30:
            last = time.time()
            if report("running", k) > budget:
                report("stopped at budget", k)
                return
    report("finished", len(left))


@app.local_entrypoint()
def submit(budget: float = 1.0, limit: int = 0):
    """Start the deployed driver. Finished files on the volume are skipped."""
    import numpy as np
    from scripts.run_fresh import DATA, SOURCES, jobs
    stored = {}
    for t in (1, 2, 3):
        z = [np.load(DATA / "stage3" / f"{t}pi" / f"opt_{r['id']}.npz") for r in SOURCES]
        stored[t] = np.array([x["pulse"][x["score"].argmax()] for x in z])
    todo = list(jobs())
    todo = todo[::len(todo) // limit][:limit] if limit else todo
    call = modal.Function.from_name(app.name, "driver").spawn(todo, stored, budget)
    print("submitted", len(todo), "jobs,", call.object_id)


@app.local_entrypoint()
def fetch():
    out = ROOT / "data" / "fresh" / "runs"
    out.mkdir(exist_ok=True)
    state = json.loads(b"".join(volume.read_file("progress.json")))
    print(state, f"{(time.time() - state['time']) / 60:.1f} min ago")

    def download(entry):
        path = out / entry.path
        path.with_suffix(".part").write_bytes(b"".join(volume.read_file(entry.path)))
        os.replace(path.with_suffix(".part"), path)
    todo = [e for e in volume.listdir("/") if e.path.endswith(".npz") and not (
        (out / e.path).exists() and (out / e.path).stat().st_size == e.size)]
    with ThreadPoolExecutor(16) as threads:
        list(threads.map(download, todo))
    print(len(todo), "files downloaded,", len(list(out.glob("*.npz"))), "of 600 here")
