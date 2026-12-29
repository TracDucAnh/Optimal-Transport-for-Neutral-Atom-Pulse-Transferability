"""Score the best pulse of each of the 600 arrays on every array (400 of Stage 1, 200 further targets).

  modal deploy scripts/modal_cross.py
  modal run scripts/modal_cross.py::submit       detached; the computer can be off
  modal run scripts/modal_cross.py::fetch        writes data/stream/cross.npz
"""
import io
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1] if HERE.parent.name == "scripts" else Path("/root")
sys.path.insert(0, str(ROOT))
CPU, MEMORY_MB = 0.5, 512
PRICE = (2 * CPU * 0.0473 + MEMORY_MB / 1024 * 0.008) / 3600        # as billed in Stage 3
TURNS = (1, 2, 3)

image = (modal.Image.debian_slim(python_version="3.12").apt_install("clang").pip_install("numpy", "scipy", "pot")
         .add_local_dir(ROOT / "atomarrays", "/root/atomarrays", ignore=["*.so", "*.tmp", "__pycache__"]))
app = modal.App("neutral-atom-cross", image=image)
volume = modal.Volume.from_name("neutral-atom-cross", create_if_missing=True)


@app.function(cpu=(CPU, 2 * CPU), memory=MEMORY_MB, timeout=1800, scaledown_window=5, retries=1, max_containers=95)
def job(rows, positions, pulses):
    """Scores of all pulses on a few arrays: (array, turns, pulse)."""
    import numpy as np
    from atomarrays.simulate import Simulator
    start = time.time()
    out = [[[sim.score(p) for p in pulses[t]] for t in TURNS for sim in [Simulator(pos, t * np.pi)]] for pos in positions]
    return rows, np.array(out), time.time() - start


@app.function(cpu=0.5, memory=1024, timeout=3600, retries=2, volumes={"/results": volume}, max_containers=1)
def driver(ids, positions, pulses, budget):
    import numpy as np
    start, spent, score = time.time(), 0.0, np.full((len(ids), 3, len(ids)), np.nan)
    order = sorted(range(len(ids)), key=lambda i: -len(positions[i]))
    groups, k = [], 0
    while k < len(order):                     # large arrays alone, small ones together
        size = {14: 1, 12: 4}.get(len(positions[order[k]]), 20)
        groups.append(order[k:k + size])
        k += size
    for rows, part, seconds in job.starmap([(g, [positions[i] for i in g], pulses) for g in groups], order_outputs=False):
        score[rows] = part
        spent += seconds * PRICE
        if spent > budget:
            print("stopped at budget", spent, flush=True)
            return
    spent += (time.time() - start) * PRICE
    np.savez_compressed("/results/cross.npz", ids=np.array(ids), score=score, spent=spent)
    volume.commit()
    print(f"finished, about ${spent:.3f}, {time.time() - start:.0f} s", flush=True)


@app.local_entrypoint()
def submit(budget: float = 0.5):
    import numpy as np
    from atomarrays import dataset
    data, pulses = ROOT / "data", {}
    old, new = dataset.load(data / "arrays.jsonl"), dataset.load(data / "fresh" / "arrays.jsonl")
    for t in TURNS:
        z = [np.load(data / "stage3" / f"{t}pi" / f"opt_{r['id']}.npz") for r in old]
        best = [x["pulse"][x["score"].argmax()] for x in z]
        z = [np.load(data / "fresh" / "runs" / f"{t}pi_{r['id']}.npz") for r in new]
        pulses[t] = np.array(best + [x["opt_pulse"][x["opt_score"].argmax()] for x in z])
    call = modal.Function.from_name(app.name, "driver").spawn(
        [r["id"] for r in old + new], [r["positions"] for r in old + new], pulses, budget)
    print("submitted", call.object_id)


@app.local_entrypoint()
def fetch():
    out = ROOT / "data" / "stream"
    out.mkdir(exist_ok=True)
    try:
        blob = b"".join(volume.read_file("cross.npz"))
    except Exception as e:                    # not there yet
        sys.exit(f"no result yet ({type(e).__name__})")
    import numpy as np
    z = np.load(io.BytesIO(blob))
    (out / "cross.npz").write_bytes(blob)
    print("fetched", z["score"].shape, "finite:", bool(np.isfinite(z["score"]).all()), f"about ${float(z['spent']):.3f}")
