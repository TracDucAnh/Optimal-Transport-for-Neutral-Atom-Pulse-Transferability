"""Numbers quoted in the proposal about the 400 arrays. Positions only, no simulation."""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import CLASS_TOTALS, load  # noqa: E402
from atomarrays.envdist import Environments, env_distance  # noqa: E402
from atomarrays.geometry import distances  # noqa: E402

R = load(ROOT / "data" / "arrays.jsonl")
cls = np.array([r["class"] for r in R])
split = np.array([r["split"] for r in R])
role = np.array([r["role"] for r in R])
deg = np.array([r["mean_degree"] for r in R])
std = np.array([r["std_degree"] for r in R])
nn = np.array([r["mean_nn_distance"] for r in R])
bonds = np.array([2 * len(r["edges"]) / r["n"] for r in R])
env = [Environments(np.array(r["positions"])) for r in R]
# Environments that are not congruent; tied choices of the last neighbour count separately
kinds = np.array([len(e.k) for e in env])


def distance_row(i):
    return [env_distance(env[i], env[j]) for j in range(i)]


def span(v):
    return f"{np.median(v):.2f} [{v.min():.2f}, {v.max():.2f}]"


if __name__ == "__main__":
    print("class: median [min, max] of mean degree | spread of degree | nn distance | blockaded neighbours | environments")
    for c in [*CLASS_TOTALS, "all"]:
        m = (cls == c) | (c == "all")
        print(f"{c:10s}", span(deg[m]), "|", span(std[m]), "|", span(nn[m]), "|", span(bonds[m]), "|", span(kinds[m]))
    print("sizes", {n: sum(r["n"] == n for r in R) for n in (6, 8, 10, 12, 14)})
    print("largest radius (um)", max(np.linalg.norm(r["positions_um"], axis=1).max() for r in R),
          "smallest distance (um)", min((distances(np.array(r["positions_um"])) + 99 * np.eye(r["n"])).min() for r in R))

    D = np.zeros((len(R), len(R)))
    with Pool(4) as workers:
        for i, row in enumerate(workers.imap(distance_row, range(len(R)), chunksize=8)):
            D[i, :i] = D[:i, i] = row
    cross = split[:, None] != split[None]
    print("smallest D0 across splits", D[cross].min())
    near = (D + 99 * np.eye(len(R))).min(1)
    print("nearest neighbour D0: median", np.median(near), "share < 0.03:", (near < 0.03).mean())
    names = list(CLASS_TOTALS)
    print("median D0 between classes", names)
    off = ~np.eye(len(R), dtype=bool)
    for a in names:
        print(f"{a:10s}", [round(float(np.median(D[(cls == a)[:, None] & (cls == b)[None] & off])), 2) for b in names])
    alike = (abs(deg[:, None] - deg) <= 0.3) & (abs(nn[:, None] - nn) <= 0.05)
    for s in ("calibration", "test"):
        p = ((split == s) & (role == "source"))[:, None] & ((split == s) & (role == "target"))[None]
        d, a = D[p], D[p & alike]
        print(f"{s}: {p.sum()} source-target pairs; D0 quartiles {np.percentile(d, [0, 25, 50, 75, 100]).round(2)}; "
              f"D0<1: {(d < 1).mean():.3f}; look-alike: {len(a)} pairs, D0 5/50/95% {np.percentile(a, [5, 50, 95]).round(2)}")
        print("   look-alikes in the same class:", (cls[np.nonzero(p & alike)[0]] == cls[np.nonzero(p & alike)[1]]).mean().round(3))
    zero = np.array([len(r["edges"]) == 0 for r in R])
    print("arrays without a blockaded pair:", {c: int(zero[cls == c].sum()) for c in names})
    per_target = (alike & ((split == "test") & (role == "source"))[:, None])[:, (split == "test") & (role == "target")].sum(0)
    print("look-alike sources per test target: min, median, max", per_target.min(), np.median(per_target), per_target.max())
