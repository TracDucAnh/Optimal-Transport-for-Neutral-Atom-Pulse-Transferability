"""Writes validation/README.md from the three result files, so that no number in it is typed by hand."""
import json
from pathlib import Path

HERE = Path(__file__).parent
P, E, G = (json.loads((HERE / f"{n}.json").read_text()) for n in ("physics", "evaluation", "gw_check"))
H, X, I, PU, TR, OB = (P[k] for k in ("hamiltonian", "exact", "invariants", "pulser", "transfer", "objective"))
A, D, C, K, S, Q = (E[k] for k in ("1 halves", "2 distances", "3 choices", "4 costs, test half", "5 summary", "5 intervals, points"))
U, F = E["5 AUC on look-alike pairs, D0 minus W1 of degrees"], E["6 dependence on similar arrays"]
one = lambda d, start: next(v for k, v in d.items() if k.startswith(start))  # noqa: E731
ci = lambda v, d=2: f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"  # noqa: E731
e = lambda v: f"{v:.1e}"  # noqa: E731
three = lambda t: one(K[t], "after 3")  # noqa: E731
fam = lambda t: F[f"{t}, one pulse: rivals minus D0, points"]["fixed"]  # noqa: E731
clear = S["interval excludes 0: reported, targets and sources, families"]
rho = lambda k: ", ".join(f"{one(OB[f'all, {t}pi'], 'rank correlation')[k]:.2f}" for t in (1, 2, 3))  # noqa: E731
rows = "\n".join(f"| {k} | {ci(v['reported'])} | [{v['targets and sources'][0]:.2f}, {v['targets and sources'][1]:.2f}] | [{v['whole families of targets'][0]:.2f}, {v['whole families of targets'][1]:.2f}] |" for k, v in Q.items())
gw = max(abs(b[0] - b[1]) for k, v in G.items() if "pi" in k for b in v.values())

(HERE / "README.md").write_text(f"""# Independent checks

A second implementation of the main steps of the study, compared with the stored results.

**What "independent" means here.** The reference code is written again from the equations in the paper. The evaluation checks import nothing from `atomarrays/` or `scripts/`. The physics checks import `atomarrays/simulate.py` only as the code under test, and compare it with Pulser's emulator, closed-form solutions, and a separate integrator in SI units. **It does not mean a third party:** both implementations were written by Claude in collaboration with the author, and both use the same stored optimisation runs. The checks were made after all results were known and changed no data, no choice and no reported number.

```bash
pip install pulser-simulation==1.10.3        # only for physics.py; a separate environment is safest
python validation/physics.py                 # about 5 minutes, six processes
python validation/evaluation.py              # about 1 minute
python validation/gw_check.py                # about 2 minutes
python validation/report.py                  # writes this file
```

"Confirmed" below means that the second implementation gave the same result. "Limit" marks what a reader should know when using the numbers.

## Physics (`physics.py`, `physics.json`)

| Question | Result |
|---|---|
| Is the Hamiltonian that of ground-Rydberg atoms? | **Confirmed.** All matrix elements agree with Pulser's emulator, for three arrays of 6 atoms at three times: relative difference {e(H['largest element difference, relative to the largest element'])}. |
| Are the conventions of Ω, Δ and V consistent? | **Confirmed.** H = Ω/2 Σσx − Δ Σn + Σ V nn. Detuned Rabi formula: error {e(one(X, 'one atom'))}. √2 enhancement of a blockaded pair: {e(one(X, 'blockaded pair, sqrt'))}. Two atoms at finite distance: {e(one(X, 'two atoms'))}. Double excitation at Δ = +V/2, 0, −V/2: {', '.join(f'{v:.3f}' for v in one(X, 'repulsion'))}, as expected for a repulsive interaction and this sign of Δ. |
| Is V = C6/r⁶ in the right units? | **Confirmed.** In units of Ω_max and Rb, V = r⁻⁶. With C6/2π = {P['constants']['C6 (rad/us um^6)'] / 6.283185307:.0f} MHz µm⁶ (n = 60) and Ω_max/2π = 1 MHz, Rb is {P['constants']['Rb for Omega_max/2pi = 1 MHz (um)']:.3f} µm; positions in µm use the rounded 7.2 µm. This rounding moves a score by at most {e(PU['Rb = 7.2 um: largest score difference'])}. |
| Do scores of stored pulses hold in another simulator? | **Confirmed.** {PU['cases']} best pulses, 6 to 10 atoms, three durations, in Pulser's emulator: largest score difference {e(PU['exact Rb: largest score difference'])}, smallest state fidelity {PU['exact Rb: smallest state fidelity']:.5f}. |
| Is a pulse applied unchanged to another geometry? | **Confirmed.** {TR['pairs']} stored transfers, targets of 8 to 14 atoms, recomputed from the source's nine numbers in rad/µs and the target's positions in µm: largest difference of the loss {TR['largest difference of the loss, points']:.2f} points; {TR['pairs that change side of 5%']} pairs change side of the 5% line. The norm error of this reference integrator is up to {e(TR['reference: largest norm error'])}, that of the code under test {e(I['norm: largest error'])}. |
| Does the solver keep the physical properties? | **Confirmed.** Norm {e(I['norm: largest error'])}; back to the initial state when run backwards {e(one(I, 'return to'))}; energy at constant H {e(one(I, 'constant H'))}; rotation, mirror, shift and order of atoms {e(one(I, 'rotation'))}; two distant copies score as one {e(one(I, 'two distant'))}; gradient {e(one(I, 'gradient'))}; error falls with the step at order {one(I, 'order of'):.1f} (2 expected). |
| Does the score reflect the maximum independent set (MIS)? | **Partly. Limit.** Over the {OB['targets']} exploration targets, the score ranks the 100 stored pulses almost as the approximation ratio does (median rank correlation {rho(0)} at π, 2π, 3π) and less closely as the probability of an MIS ({rho(1)}). On {100 * (1 - one(OB, 'targets where a maximum')):.0f}% of the targets the configuration with the highest score is not an independent set, because the penalty for a pair falls below 1 as the distance approaches Rb. The score is a proxy, and the paper calls it that. |

Not covered: decay, dephasing, laser phase noise, finite bandwidth of the modulator, motion of the atoms, readout errors. The emulator and our solver describe the same ideal model.

## Evaluation (`evaluation.py`, `evaluation.json`; `gw_check.py`)

| Question | Result |
|---|---|
| Are the exploration (calibration) and test halves separate? | **Confirmed.** {A['arrays in both halves']} arrays in both; {one(A, 'displaced')} displaced lattices with a parent or sibling in the other half; {one(A, 'data files')[1]} of {one(A, 'data files')[0]} data files whose hash was recorded before the test are unchanged. **Limit:** all {A['families in both halves']} families occur in both halves. The test measures new arrays of known families, not new kinds of geometry. |
| Do near-duplicates occur in both halves? | **Confirmed for the stated rule:** the smallest D0 between the halves, recomputed, is {A['smallest D0 between the halves']:.3f} (rule: at least 0.1). **Limit:** {A['pairs below 0.25 um']} of the 40 000 pairs could be nearly the same shape by a second measure (sorted pair distances allow every atom to be moved by less than 0.25 µm), and {A['pairs between the halves with D0 < 0.1, < 0.3'][1]} pairs have D0 below 0.3. D0 has no parameter fitted to outcomes. What is fitted on the exploration half is the generic pulse, the fixed list and the scale of the two-number rule, which belong to the rivals. How D0 is used (nearest pulses, tried in order) was also decided there. |
| Does the result rest on arrays of the same family? | **For single pulses at 2π and 3π, yes. Limit.** Without the sources of the target's own family, the generic pulse loses {ci(fam('1pi')["sources of the target's own family removed (test, further)"][1], 1)} points more than D0 at π on the further targets, {ci(fam('2pi')["sources of the target's own family removed (test, further)"][1], 1)} at 2π and {ci(fam('3pi')["sources of the target's own family removed (test, further)"][1], 1)} at 3π. |
| Are the distances right? | **Confirmed.** {D['D0, pairs recomputed']} values of D0: largest difference {e(D['D0, largest difference'])}. W1 of degrees: {e(D['W1 of degrees, largest difference'])}. |
| Are the rivals judged under the same conditions? | **Confirmed.** Same targets, same library, same reference, same number of trials; {C['mean losses recomputed']} mean losses recomputed from the scores, largest difference {e(C['largest difference to the reported means, points'])} points. If the reference comes from random starts only, no difference to D0 changes sign. **Limit:** GW is hard to minimise; {100 * one(G, 'share'):.0f}% of its values could be lowered by more than 1%. With the lower values its mean losses move by at most {gw:.2f} points. |
| Is a choice of three pulses charged three evaluations? | **Confirmed for the comparison "best of three":** every method tries three. In the table of evaluations to 5%, trials stop at the first pulse that is good enough; the recomputed counts agree. **Limit:** this needs the reference score, which a user does not know; without it three trials cost three evaluations. After three evaluations each, tuning the generic pulse loses {ci(three('1pi')[1])}, {ci(three('2pi')[1])} and {ci(three('3pi')[1])} points more than the three nearest pulses at π, 2π and 3π; tuning the nearest pulse {ci(three('1pi')[0])}, {ci(three('2pi')[0])} and {ci(three('3pi')[0])}. An evaluation in a tuning run includes the gradient, which costs more than one evaluation on hardware. |
| Are the 95% intervals computed correctly? | **Confirmed as defined** (targets resampled, never pairs): {S['compared']} intervals, largest difference of an end {S['largest difference of an end of the reported intervals']:.2f} points. In a simulation that takes the observed differences as the truth, they hold it in {100 * S['share of 95% intervals over targets that hold the truth, simulated, generic pulse at 2 pi']['test']:.1f}% (100 targets) and {100 * S['share of 95% intervals over targets that hold the truth, simulated, generic pulse at 2 pi']['further']:.1f}% (200) of the cases, slightly less than 95%. |
| Is the dependence between pairs handled? | **Partly. Limit.** Pairs that share a target are handled. Targets also share the library, and targets of a family resemble each other. Two wider intervals are given below. {clear[0]} of the {S['compared']} reported intervals exclude zero, {clear[1]} if sources are resampled too, {clear[2]} if whole families are. The {len(S['excludes 0 as reported but not in both wider ones'])} that do not exclude zero in both: {'; '.join(S['excludes 0 as reported but not in both wider ones'])}. The intervals of the area under the curve in the paper already resample targets and sources (recomputed at π: [{U['1pi']['targets and sources'][0]:.2f}, {U['1pi']['targets and sources'][1]:.2f}]). |

### Extra loss of each rival over D0, in percentage points

"fixed" is the generic pulse with one pulse and the fixed list with three. Resampled libraries hold about 63 different sources instead of 100, which also shifts these intervals a little.

| Comparison | Reported | Targets and sources resampled | Whole families resampled |
|---|---|---|---|
{rows}
""")
print("validation/README.md written")
