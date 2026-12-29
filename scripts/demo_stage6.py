"""A small sample of the measured shots of Kim et al. with our predictions, for the project page.

  demo_stage6.py      needs data/stage6/raw (fetch_stage6.py); writes data/stage6/demo_shots.json

The shots are a random sample (fixed seed) of the locked part, which has been opened: they are shown, not judged.
The model and every parameter are those of run_stage6.py --open-locked.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays import grid  # noqa: E402
from scripts.run_stage6 import DATA, LONG, MAIN, SHORT, shots_of  # noqa: E402

SHOTS = 20                                      # per sweep time
SEED = 2026


def predictions(exp, kappas):
    """Predicted chance of every atom of every shot: by its degree, and by its environment for each size m."""
    load, hit, train = shots_of(exp, True)
    test = train == 0
    learned = load[train > 0].astype(bool)
    p = {"degree": grid.calibrate(grid.degree_rate(load, hit, train), load, hit, train),
         "1": grid.calibrate(None, load, hit, train)}
    prev = np.full(load.shape, hit[train > 0].sum() / learned.sum(), np.float32)
    for m in grid.SIZES[1:]:
        prev = grid.environment_rate(load, hit, train, m, kappas[str(m)], prev)[0]
        p[str(m)] = grid.calibrate(prev, load, hit, train)
    pick = np.sort(np.random.default_rng([SEED, exp]).choice(int(test.sum()), SHOTS, replace=False))
    bits = {k: float(grid.shot_loss(v[test], load[test], hit[test]).sum() / load[test].sum()) for k, v in p.items()}
    shots = [{"filled": np.flatnonzero(a).tolist(), "excited": "".join(str(int(x)) for x in b[a > 0]),
              **{k: [int(round(100 * float(x))) for x in v[test][i][a > 0]] for k, v in p.items()}}
             for i, a, b in ((i, load[test][i], hit[test][i]) for i in pick)]
    return {"sweep": grid.SWEEP[exp], "exp": exp, "judged": int(test.sum()), "bits": bits, "shots": shots}


def main():
    frozen = json.loads((DATA / "frozen6.json").read_text())
    published = json.loads((DATA / "results_locked.json").read_text())
    out = []
    for exp in (SHORT, MAIN, LONG):
        x = predictions(exp, frozen[str(exp)])
        for m in grid.SIZES[1:]:                # the same numbers as the stored run, over all locked shots
            gain = 1000 * (x["bits"]["1"] - x["bits"][str(m)])
            assert abs(gain - published[str(exp)]["gain"][f"m{m}"][0]) < .05, (exp, m, gain)
        out.append(x)
        print("Exp.", exp, "done", flush=True)
    (DATA / "demo_shots.json").write_text(json.dumps({"rows": grid.ROWS, "cols": grid.COLS, "spacing": grid.SPACING, "runs": out}, separators=(",", ":")))


if __name__ == "__main__":
    main()
