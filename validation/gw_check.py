"""Was GW, a rival, held back by poor minimisation? GW is not convex, and the stored values are the best of 200 starts.

  gw_check.py       about two minutes; writes validation/gw_check.json

Runs 60 other random starts for each of the 10 000 test pairs, keeps the lower value, and chooses again. Needs POT.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import ot

sys.path.insert(0, str(Path(__file__).parent))
from evaluation import DATA, PART, ROOT, TURNS, best, matrix, pick  # noqa: E402

T, S = PART["test", "target"], PART["test", "source"]


def job(i):
    (K, _), rng, out = matrix(T[i]), np.random.default_rng([i, 78]), []
    p = np.full(len(K), 1 / len(K))
    for s in S:
        L, _ = matrix(s)
        q = np.full(len(L), 1 / len(L))
        out.append(min(float(ot.gromov.gromov_wasserstein2(K, L, p, q, "square_loss", G0=ot.emd(p, q, rng.random((len(p), len(q)))))) for _ in range(60)))
    return out


if __name__ == "__main__":
    with Pool(6) as pool:
        ours = np.array(pool.map(job, range(100), 1))
    stored = np.load(DATA / "stage2" / "distances.npz")["test/GW"]
    low, out = np.minimum(ours, stored), {}
    out["share of the 10 000 pairs whose stored value could be lowered by more than 1%"] = float((ours < .99 * stored).mean())
    for t in TURNS:
        loss = np.full((100, 100), np.nan)
        row, col = ({r["id"]: k for k, r in enumerate(x)} for x in (T, S))
        for line in open(DATA / "stage3" / f"outcomes_{t}pi.jsonl"):
            x = json.loads(line)
            if x["split"] == "test" and x["tuned"] != "reverse":
                loss[row[x["target"]], col[x["source"]]] = x["loss"]
        out[f"{t}pi: mean loss of GW as reported and with the lower values, %"] = {f"best of {k}": [float(100 * best(loss, pick(g, k)).mean()) for g in (stored, low)] for k in (1, 3)}
    (ROOT / "validation" / "gw_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
