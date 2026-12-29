"""Our scores against QuTiP's adaptive integrator on stored best pulses. Writes data/stage3/solver_check.json."""
import json
import sys
from pathlib import Path

import numpy as np
import qutip as qt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.dataset import load  # noqa: E402
from atomarrays.geometry import distances  # noqa: E402
from atomarrays.simulate import Simulator, violation_weight  # noqa: E402


def qutip_score(pos, theta, T):
    """Pulse taken as continuous piecewise-linear functions, not as our time steps."""
    n, r = len(pos), distances(pos) + 1e9 * np.eye(len(pos))
    site = lambda op, i: qt.tensor([op if k == i else qt.qeye(2) for k in range(n)])  # noqa: E731
    x, num = [site(qt.sigmax(), i) for i in range(n)], [site(qt.basis(2, 1).proj(), i) for i in range(n)]
    H0 = sum(r[i, j] ** -6.0 * num[i] * num[j] for i in range(n) for j in range(i))
    omega, delta = np.r_[0, theta[:4], 0], theta[4:]
    H = [H0, [sum(x) / 2, lambda t: np.interp(t / T, np.linspace(0, 1, 6), omega)],
         [-sum(num), lambda t: np.interp(t / T, np.linspace(0, 1, 5), delta)]]
    obs = (sum(num) - sum(violation_weight(r)[i, j] * num[i] * num[j] for i in range(n) for j in range(i))) / n
    psi = qt.sesolve(H, qt.tensor([qt.basis(2, 0)] * n), [0, T],
                     options={"atol": 1e-10, "rtol": 1e-9, "nsteps": 10**6, "max_step": T / 40}).states[-1]
    return qt.expect(obs, psi)


if __name__ == "__main__":
    records = [r for r in load(ROOT / "data" / "arrays.jsonl") if r["n"] <= 8]
    rng, rows = np.random.default_rng(0), []
    for r in rng.permutation(np.array(records, object))[:24]:
        for t in (1, 2, 3):
            z = np.load(ROOT / "data" / "stage3" / f"{t}pi" / f"opt_{r['id']}.npz")
            theta, T = z["pulse"][z["score"].argmax()], t * np.pi
            ours, ref = Simulator(r["positions"], T).score(theta), qutip_score(np.array(r["positions"]), theta, T)
            rows.append({"id": r["id"], "n": r["n"], "turns": t, "ours": ours, "qutip": ref})
    # Larger arrays: our own steps against steps four times shorter
    fine = []
    big = [r for r in load(ROOT / "data" / "arrays.jsonl") if r["n"] >= 12]
    for r in rng.permutation(np.array(big, object))[:12]:
        for t in (1, 2, 3):
            z = np.load(ROOT / "data" / "stage3" / f"{t}pi" / f"opt_{r['id']}.npz")
            theta, T = z["pulse"][z["score"].argmax()], t * np.pi
            fine.append(abs(Simulator(r["positions"], T).score(theta) - Simulator(r["positions"], T, steps=192 * t).score(theta)))
    err = [abs(x["ours"] - x["qutip"]) for x in rows]
    out = {"cases": len(rows), "largest difference to QuTiP": max(err), "median": float(np.median(err)),
           "cases of 12 and 14 atoms": len(fine), "largest change with steps four times shorter": max(fine)}
    (ROOT / "data" / "stage3" / "solver_check.json").write_text(json.dumps({**out, "rows": rows}, indent=1))
    print(out)
