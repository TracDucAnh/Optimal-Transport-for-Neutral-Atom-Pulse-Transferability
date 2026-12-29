"""Does the simulation follow the Rydberg model the paper states? Independent checks; writes validation/physics.json.

  physics.py [part ...]     parts: hamiltonian pulser exact invariants transfer objective

Two references share no code with the solver under test (atomarrays/evolve.c): the emulator of Pulser, and `si_run` below,
which takes micrometres, microseconds and rad/us, and C6 from Pulser's device.
Needs pulser-simulation, which is not in requirements.txt.
"""
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays.simulate import Simulator, random_pulse, violation_weight  # noqa: E402  (under test)

DATA = ROOT / "data"
C6, OMEGA = 865723.02, 2 * np.pi                    # rad/us um^6 (n = 60), rad/us
RB = (C6 / OMEGA) ** (1 / 6)                        # um
ARRAYS = [json.loads(x) for x in open(DATA / "arrays.jsonl")]
BY = {r["id"]: r for r in ARRAYS}


# ---------------------------------------------------------------- reference in SI units
def bits(n):
    return np.array([[(z >> i) & 1 for i in range(n)] for z in range(2**n)], float)


def si_energy(um):
    """Diagonal interaction of every configuration, rad/us, one pair at a time."""
    b, e = bits(len(um)), 0
    for i in range(len(um)):
        for j in range(i):
            e = e + C6 / np.sum((um[i] - um[j]) ** 2) ** 3 * b[:, i] * b[:, j]
    return np.zeros(2 ** len(um)) + e


def si_wave(theta, t, T):
    """(Omega, Delta) in rad/us at time t of a pulse of T us."""
    return (OMEGA * np.interp(t, np.linspace(0, T, 6), [0, *theta[:4], 0]), OMEGA * np.interp(t, np.linspace(0, T, 5), theta[4:]))


def si_run(um, theta, T):
    """Runge-Kutta of order 4 on i dpsi/dt = H psi."""
    n, e = len(um), si_energy(um)
    k = bits(n).sum(1)

    def rhs(t, y):
        om, de = si_wave(theta, t, T)
        a = y.reshape((2,) * n)
        flipped = sum(np.flip(a, i) for i in range(n)).reshape(-1)
        return -1j * (om / 2 * flipped + (e - de * k) * y)
    steps = int(np.ceil(T * max(600, 4.4 * (e.max() + 4 * OMEGA * n))))
    h, y = T / steps, np.zeros(2**n, complex)
    y[0] = 1
    for s in range(steps):
        t = s * h
        a = rhs(t, y)
        b = rhs(t + h / 2, y + h / 2 * a)
        c = rhs(t + h / 2, y + h / 2 * b)
        y = y + h / 6 * (a + 2 * b + 2 * c + rhs(t + h, y + h * c))
    return y


def score_from(prob, pos):
    """Equation (2) of the paper, written as a plain sum over pairs."""
    b, n = bits(len(pos)), len(pos)
    s = b.sum(1)
    for i in range(n):
        for j in range(i):
            r = np.linalg.norm(pos[i] - pos[j])
            x = min(max((1.2 - r) / (1.2 - .83), 0), 1)
            s = s - (3 * x**2 - 2 * x**3) * b[:, i] * b[:, j]
    return float(prob @ s) / n


def ours(pos, theta, turns):
    sim = Simulator(pos, turns * np.pi)
    f = sim.score(theta)
    return f, sim.work[:2 ** len(pos)] + 1j * sim.work[2 ** len(pos):2 * 2 ** len(pos)]


def best(name, t):
    z = np.load(DATA / "stage3" / f"{t}pi" / f"opt_{name}.npz")
    return z["pulse"][z["score"].argmax()]


# ---------------------------------------------------------------- checks
def pulser_emulator(um, theta, T):
    from dataclasses import replace

    from pulser import AnalogDevice, MockDevice, Pulse, Register, Sequence
    from pulser.waveforms import CustomWaveform
    from pulser_simulation import QutipEmulator
    device = replace(MockDevice, rydberg_level=AnalogDevice.rydberg_level)      # MockDevice alone means n = 70, another C6
    assert abs(device.interaction_coeff - C6) < 1e-6
    t = np.arange(round(1000 * T)) / 1000
    om, de = np.array([si_wave(theta, x, T) for x in t]).T
    seq = Sequence(Register.from_coordinates(um, center=False, prefix="q"), device)
    seq.declare_channel("ch", "rydberg_global")
    seq.add(Pulse(CustomWaveform(om), CustomWaveform(de), 0), "ch")
    return QutipEmulator.from_sequence(seq, sampling_rate=1.0, evaluation_times="Minimal")


def pulser_order(n):
    """Position in Pulser's basis (|r> first, atom 0 leftmost) of our configuration z (bit i = atom i excited)."""
    return np.array([sum((1 - ((z >> i) & 1)) << (n - 1 - i) for i in range(n)) for z in range(2**n)])


def hamiltonian():
    """Matrix of H(t): SI reference against Pulser, element by element."""
    rng, worst = np.random.default_rng(1), 0
    for name in ("square-000", "random-006", "pairs-000"):
        um = np.array(BY.get(name, ARRAYS[0])["positions"]) * RB
        n, theta, T = len(um), random_pulse(rng), 1.0
        emu, p = pulser_emulator(um, theta, T), pulser_order(n)
        for t in (100, 437, 820):
            H = emu.get_hamiltonian(t).full()[np.ix_(p, p)]
            om, de = si_wave(theta, t / 1000, T)
            mine = np.diag(si_energy(um) - de * bits(n).sum(1)).astype(complex)
            for z in range(2**n):
                for i in range(n):
                    mine[z ^ (1 << i), z] += om / 2
            worst = max(worst, abs(H - mine).max() / abs(mine).max())
    return {"largest element difference, relative to the largest element": worst}


def pulser_job(job):
    warnings.simplefilter("ignore")
    name, t = job
    r, theta = BY[name], best(name, t)
    pos, n = np.array(r["positions"]), r["n"]
    f, psi = ours(pos, theta, t)
    out = {"id": name, "n": n, "turns": t, "ours": f}
    for key, um in (("exact Rb", pos * RB), ("Rb = 7.2 um", np.array(r["positions_um"]))):
        q = pulser_emulator(um, theta, t / 2).run().get_final_state().full()[:, 0][pulser_order(n)]
        out[key] = score_from(abs(q) ** 2, pos)
        out[key + ", fidelity"] = float(abs(np.vdot(q, psi)) ** 2)
    return out


def pulser(pool):
    """Stored best pulses run by Pulser's emulator, on lengths scaled with the exact Rb and with the rounded 7.2 um."""
    rng = np.random.default_rng(2)
    names = rng.choice([r["id"] for r in ARRAYS if r["n"] <= 10], 20, replace=False)
    rows = pool.map(pulser_job, [(str(n), t) for n in names for t in (1, 2, 3)], 1)
    d = {k: [abs(x["ours"] - x[k]) for x in rows] for k in ("exact Rb", "Rb = 7.2 um")}
    return {"cases": len(rows), "exact Rb: largest score difference": max(d["exact Rb"]),
            "exact Rb: smallest state fidelity": min(x["exact Rb, fidelity"] for x in rows),
            "Rb = 7.2 um: largest score difference": max(d["Rb = 7.2 um"]), "Rb = 7.2 um: median": float(np.median(d["Rb = 7.2 um"])),
            "Rb = 7.2 um: largest relative difference": max(abs(x["Rb = 7.2 um"] / x["ours"] - 1) for x in rows)}


def constant(pos, om, de, T, steps=4000):
    """State after a constant drive, through the C code under test."""
    sim = Simulator(pos, T, steps=steps)
    sim.to_omega, sim.to_delta = np.ones((steps, 4)) / 4, np.ones((steps, 5)) / 5
    sim.score(np.r_[np.full(4, om), np.full(5, de)])
    return sim.work[:2 ** len(pos)] + 1j * sim.work[2 ** len(pos):2 * 2 ** len(pos)]


def exact():
    """Closed-form cases and signs."""
    out, one = {}, np.zeros((1, 2))
    err = []
    for om, de, T in ((1, 0, 2.3), (.6, .8, 5.1), (1, -2.5, 7.0)):
        w = np.hypot(om, de)
        err.append(abs(abs(constant(one, om, de, T)[1]) ** 2 - (om / w * np.sin(w * T / 2)) ** 2))
    out["one atom, detuned Rabi formula: largest error"] = max(err)
    near = np.array([[0, 0], [.3, 0]])
    psi = constant(near, 1, 0, 2.0, 40000)
    out["blockaded pair, sqrt(2) enhancement: error"] = abs(abs(psi[1]) ** 2 + abs(psi[2]) ** 2 - np.sin(np.sqrt(2) * 2.0 / 2) ** 2)
    out["blockaded pair: double excitation"] = abs(psi[3]) ** 2
    err = []
    for r, om, de, T in ((1.0, 1, 0, 4.0), (.9, .7, .9, 6.0), (1.3, 1, -1, 9.0)):
        V, s = r**-6, np.sqrt(2)
        H = np.array([[0, om / s, 0], [om / s, -de, om / s], [0, om / s, V - 2 * de]])
        q = expm(-1j * H * T)[:, 0]
        err.append(abs(abs(constant(np.array([[0, 0], [r, 0]]), om, de, T)[3]) ** 2 - abs(q[2]) ** 2))
    out["two atoms at finite distance, 3-level solution: largest error"] = max(err)
    pair = lambda de: abs(constant(np.array([[0, 0], [.7, 0]]), .5, de, 40.0)[3]) ** 2  # noqa: E731
    V = .7**-6
    out["repulsion and sign of Delta: double excitation at Delta = +V/2, 0, -V/2"] = [pair(V / 2), pair(0), pair(-V / 2)]
    return out


def invariants():
    """Properties the exact dynamics has."""
    rng = np.random.default_rng(3)
    norm, back, energy, sym, grad, order, split = [], [], [], [], [], [], []
    for r in [ARRAYS[i] for i in rng.choice(len(ARRAYS), 12, replace=False)]:
        pos, theta, t = np.array(r["positions"]), random_pulse(rng), int(rng.integers(1, 4))
        n = len(pos)
        f, psi = ours(pos, theta, t)
        norm.append(abs(np.vdot(psi, psi).real - 1))
        a = rng.uniform(0, 6)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([1, -1])
        sym.append(abs(ours((pos @ R + 3.3)[rng.permutation(n)], theta, t)[0] - f))
        c = np.r_[theta[:4], theta[4:]]
        S = lambda k: Simulator(pos, t * np.pi, steps=48 * t * k).score(c)  # noqa: E731
        fine = S(16)
        order.append(np.log2(abs(S(1) - fine) / abs(S(2) - fine)))
        sim = Simulator(pos, t * np.pi)
        g = sim.score_and_gradient(theta)[1]
        # after the backward sweep the code must be back at |0...0>
        back.append(1 - sim.work[0] ** 2 - sim.work[2**n] ** 2)
        fd = [(sim.score(theta + e) - sim.score(theta - e)) / 2e-5 for e in 1e-5 * np.eye(9)]
        grad.append(abs(g - fd).max())
        if n <= 8:
            e, k = si_energy(pos * RB) / OMEGA, bits(n).sum(1)
            y = constant(pos, .8, .9, 6.0)
            H = lambda v: .4 * sum(np.flip(v.reshape((2,) * n), i) for i in range(n)).reshape(-1) + (e - .9 * k) * v  # noqa: E731
            energy.append(abs(np.vdot(y, H(y)).real))                 # it is 0 in |0...0>
        if n == 6:
            far = np.vstack([pos, pos + [60, 0]])
            split.append(abs(Simulator(far, t * np.pi).score(theta) - f))
    return {"norm: largest error": max(norm), "return to |0...0> after running backwards: largest error": max(map(abs, back)),
            "constant H, energy: largest drift (units of Omega_max)": max(energy),
            "rotation, mirror, shift, new order of atoms: largest change": max(sym), "gradient against differences: largest error": max(grad),
            "order of convergence in the step: median": float(np.median(order)), "two distant copies score as one: largest change": max(split, default=None)}


def transfer_job(job):
    """One stored pair: the source's own nine numbers and T, applied to the target's atoms in SI units."""
    s, t, turns, k = job
    pos = np.array(BY[t]["positions"])
    y = si_run(pos * RB, best(s, turns), turns / 2)
    stored = np.load(DATA / "stage3" / f"{turns}pi" / f"transfer_{t}.npz")["reuse"][k]
    return {"source": s, "target": t, "turns": turns, "n": len(pos), "reference": score_from(abs(y) ** 2, pos), "stored": float(stored), "norm": float(abs(np.vdot(y, y)) - 1)}


def transfer(pool):
    """Stored transfer scores and losses, recomputed by the SI reference."""
    rng, jobs, loss = np.random.default_rng(4), [], {}
    for turns in (1, 2, 3):
        rows, seen = [], {}
        for x in open(DATA / "stage3" / f"outcomes_{turns}pi.jsonl"):
            r = json.loads(x)
            if r["tuned"] == "reverse":
                continue
            k = seen[r["target"]] = seen.get(r["target"], -1) + 1
            rows.append((r["source"], r["target"], turns, k))
            loss[r["source"], r["target"], turns] = (r["loss"], r["reference"])
        jobs += [rows[i] for i in rng.choice(len(rows), 20, replace=False)]
    jobs.sort(key=lambda j: -BY[j[1]]["n"] * 10 - j[2])
    rows = pool.map(transfer_job, jobs, 1)
    for r in rows:
        old, ref = loss[r["source"], r["target"], r["turns"]]
        r["loss"], r["loss stored"] = 1 - r["reference"] / ref, old
    return {"pairs": len(rows), "sizes": sorted({r["n"] for r in rows}), "largest score difference": max(abs(r["reference"] - r["stored"]) for r in rows),
            "largest difference of the loss, points": 100 * max(abs(r["loss"] - r["loss stored"]) for r in rows),
            "pairs that change side of 5%": sum((r["loss"] <= .05) != (r["loss stored"] <= .05) for r in rows), "reference: largest norm error": max(abs(r["norm"]) for r in rows)}


def objective_job(name):
    """One exploration target: the diagonal of the score against the MIS of its blockade graph, and 100 stored pulses on it."""
    r = BY[name]
    pos, n = np.array(r["positions"]), r["n"]
    b, d = bits(n), np.linalg.norm(pos[:, None] - pos[None], axis=2) + 9 * np.eye(n)
    size, clash = b.sum(1), ((b @ (d <= 1)) * b).sum(1) / 2
    soft = size - ((b @ violation_weight(d)) * b).sum(1) / 2
    alpha = size[clash == 0].max()
    top = soft >= soft.max() - 1e-9
    out = {"class": r["class"], "alpha": alpha, "soft": soft.max(), "independent": bool((clash[top] == 0).any()), "edges": int(clash.max() > 0),
           "best independent set scores": float(soft[(clash == 0) & (size == alpha)].max())}
    for t in (1, 2, 3):
        rows = []
        for s in [x["id"] for x in ARRAYS if (x["split"], x["role"]) == (r["split"], "source")] + [name]:
            f, psi = ours(pos, best(s, t), t)
            p = abs(psi) ** 2
            rows.append((f, p @ (size - clash) / alpha, p[clash == 0].sum(), p[(clash == 0) & (size == alpha)].sum(), p @ clash / max((d <= 1).sum() / 2, 1)))
        R = np.array(rows)
        out[t] = {"own": R[-1].tolist(), "rho ratio": spearmanr(R[:-1, 0], R[:-1, 1])[0], "rho P(MIS)": spearmanr(R[:-1, 0], R[:-1, 3])[0],
                  "ratio: best of library, pick by score": [R[:-1, 1].max(), R[R[:-1, 0].argmax(), 1]], "P(MIS): best, pick by score": [R[:-1, 3].max(), R[R[:-1, 0].argmax(), 3]]}
    return out


def objective(pool):
    """MIS: edges are pairs within Rb. Ratio: mean of (excited atoms - excited edges) / MIS size. Exploration half only."""
    rows = pool.map(objective_job, [r["id"] for r in ARRAYS if (r["split"], r["role"]) == ("calibration", "target")], 1)
    out = {"targets": len(rows), "largest possible score / MIS size: median, max": [float(np.median([x["soft"] / x["alpha"] for x in rows])), max(x["soft"] / x["alpha"] for x in rows)],
           "targets where a maximum of the score is an independent set": float(np.mean([x["independent"] for x in rows])),
           "best score of an MIS / largest possible: median, min": [float(f([x["best independent set scores"] / x["soft"] for x in rows])) for f in (np.median, np.min)]}
    for group in ("all", "lines", "regular", "irregular", "clustered", "sparse"):
        g = [x for x in rows if group in ("all", x["class"])]
        for t in (1, 2, 3):
            own = np.array([x[t]["own"] for x in g])
            out[f"{group}, {t}pi"] = {
                "own pulse: score, ratio, P(independent), P(MIS), share of edges excited": own.mean(0).round(3).tolist(),
                "rank correlation of score with ratio, with P(MIS): median over targets": [round(float(np.nanmedian([x[t][k] for x in g])), 3) for k in ("rho ratio", "rho P(MIS)")],
                "ratio: best of library, pick by score": np.mean([x[t]["ratio: best of library, pick by score"] for x in g], 0).round(3).tolist(),
                "P(MIS): best of library, pick by score": np.mean([x[t]["P(MIS): best, pick by score"] for x in g], 0).round(3).tolist()}
    return out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["hamiltonian", "pulser", "exact", "invariants", "transfer", "objective"]
    path = ROOT / "validation" / "physics.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out["constants"] = {"C6 (rad/us um^6)": C6, "Rb for Omega_max/2pi = 1 MHz (um)": RB, "Omega_max/2pi (MHz) for which Rb = 7.2 um": C6 / 7.2**6 / (2 * np.pi)}
    with Pool(6) as pool:
        for name in parts:
            f = globals()[name]
            out[name] = f(pool) if f.__code__.co_argcount else f()
            print(name, json.dumps(out[name], indent=1), flush=True)
    path.write_text(json.dumps(out, indent=1))
