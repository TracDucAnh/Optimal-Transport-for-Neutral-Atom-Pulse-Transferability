# Independent checks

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
| Is the Hamiltonian that of ground-Rydberg atoms? | **Confirmed.** All matrix elements agree with Pulser's emulator, for three arrays of 6 atoms at three times: relative difference 7.0e-07. |
| Are the conventions of Ω, Δ and V consistent? | **Confirmed.** H = Ω/2 Σσx − Δ Σn + Σ V nn. Detuned Rabi formula: error 2.6e-08. √2 enhancement of a blockaded pair: 3.7e-07. Two atoms at finite distance: 2.2e-07. Double excitation at Δ = +V/2, 0, −V/2: 0.838, 0.002, 0.000, as expected for a repulsive interaction and this sign of Δ. |
| Is V = C6/r⁶ in the right units? | **Confirmed.** In units of Ω_max and Rb, V = r⁻⁶. With C6/2π = 137784 MHz µm⁶ (n = 60) and Ω_max/2π = 1 MHz, Rb is 7.187 µm; positions in µm use the rounded 7.2 µm. This rounding moves a score by at most 6.7e-04. |
| Do scores of stored pulses hold in another simulator? | **Confirmed.** 60 best pulses, 6 to 10 atoms, three durations, in Pulser's emulator: largest score difference 2.1e-04, smallest state fidelity 0.99992. |
| Is a pulse applied unchanged to another geometry? | **Confirmed.** 60 stored transfers, targets of 8 to 14 atoms, recomputed from the source's nine numbers in rad/µs and the target's positions in µm: largest difference of the loss 0.11 points; 0 pairs change side of the 5% line. The norm error of this reference integrator is up to 5.9e-05, that of the code under test 1.5e-14. |
| Does the solver keep the physical properties? | **Confirmed.** Norm 1.5e-14; back to the initial state when run backwards 2.7e-14; energy at constant H 1.1e-06; rotation, mirror, shift and order of atoms 5.0e-16; two distant copies score as one 2.4e-12; gradient 1.7e-10; error falls with the step at order 1.9 (2 expected). |
| Does the score reflect the maximum independent set (MIS)? | **Partly. Limit.** Over the 100 exploration targets, the score ranks the 100 stored pulses almost as the approximation ratio does (median rank correlation 0.99, 0.99, 0.99 at π, 2π, 3π) and less closely as the probability of an MIS (0.67, 0.88, 0.93). On 21% of the targets the configuration with the highest score is not an independent set, because the penalty for a pair falls below 1 as the distance approaches Rb. The score is a proxy, and the paper calls it that. |

Not covered: decay, dephasing, laser phase noise, finite bandwidth of the modulator, motion of the atoms, readout errors. The emulator and our solver describe the same ideal model.

## Evaluation (`evaluation.py`, `evaluation.json`; `gw_check.py`)

| Question | Result |
|---|---|
| Are the exploration (calibration) and test halves separate? | **Confirmed.** 0 arrays in both; 0 displaced lattices with a parent or sibling in the other half; 7 of 7 data files whose hash was recorded before the test are unchanged. **Limit:** all 17 families occur in both halves. The test measures new arrays of known families, not new kinds of geometry. |
| Do near-duplicates occur in both halves? | **Confirmed for the stated rule:** the smallest D0 between the halves, recomputed, is 0.103 (rule: at least 0.1). **Limit:** 11 of the 40 000 pairs could be nearly the same shape by a second measure (sorted pair distances allow every atom to be moved by less than 0.25 µm), and 192 pairs have D0 below 0.3. D0 has no parameter fitted to outcomes. What is fitted on the exploration half is the generic pulse, the fixed list and the scale of the two-number rule, which belong to the rivals. How D0 is used (nearest pulses, tried in order) was also decided there. |
| Does the result rest on arrays of the same family? | **For single pulses at 2π and 3π, yes. Limit.** Without the sources of the target's own family, the generic pulse loses 2.0 [1.7, 2.4] points more than D0 at π on the further targets, 0.1 [-0.4, 0.6] at 2π and -0.5 [-1.0, -0.1] at 3π. |
| Are the distances right? | **Confirmed.** 50000 values of D0: largest difference 8.4e-06. W1 of degrees: 0.0e+00. |
| Are the rivals judged under the same conditions? | **Confirmed.** Same targets, same library, same reference, same number of trials; 150 mean losses recomputed from the scores, largest difference 2.3e-14 points. If the reference comes from random starts only, no difference to D0 changes sign. **Limit:** GW is hard to minimise; 7% of its values could be lowered by more than 1%. With the lower values its mean losses move by at most 0.24 points. |
| Is a choice of three pulses charged three evaluations? | **Confirmed for the comparison "best of three":** every method tries three. In the table of evaluations to 5%, trials stop at the first pulse that is good enough; the recomputed counts agree. **Limit:** this needs the reference score, which a user does not know; without it three trials cost three evaluations. After three evaluations each, tuning the generic pulse loses 0.64 [0.50, 0.80], 0.29 [0.10, 0.48] and -0.05 [-0.33, 0.23] points more than the three nearest pulses at π, 2π and 3π; tuning the nearest pulse -0.04 [-0.10, 0.04], 0.58 [-0.07, 1.37] and 0.71 [-0.01, 1.60]. An evaluation in a tuning run includes the gradient, which costs more than one evaluation on hardware. |
| Are the 95% intervals computed correctly? | **Confirmed as defined** (targets resampled, never pairs): 48 intervals, largest difference of an end 0.10 points. In a simulation that takes the observed differences as the truth, they hold it in 92.5% (100 targets) and 93.7% (200) of the cases, slightly less than 95%. |
| Is the dependence between pairs handled? | **Partly. Limit.** Pairs that share a target are handled. Targets also share the library, and targets of a family resemble each other. Two wider intervals are given below. 41 of the 48 reported intervals exclude zero, 37 if sources are resampled too, 41 if whole families are. The 5 that do not exclude zero in both: 1pi, best of 3, test, two_numbers; 2pi, best of 3, test, w1_degree; 2pi, best of 3, test, two_numbers; 3pi, best of 3, test, w1_degree; 3pi, best of 3, test, fixed. The intervals of the area under the curve in the paper already resample targets and sources (recomputed at π: [0.13, 0.39]). |

### Extra loss of each rival over D0, in percentage points

"fixed" is the generic pulse with one pulse and the fixed list with three. Resampled libraries hold about 63 different sources instead of 100, which also shifts these intervals a little.

| Comparison | Reported | Targets and sources resampled | Whole families resampled |
|---|---|---|---|
| 1pi, best of 1, test, w1_degree | 0.54 [0.24, 0.88] | [0.24, 1.09] | [0.24, 0.93] |
| 1pi, best of 1, test, two_numbers | 0.66 [0.27, 1.15] | [0.25, 1.23] | [0.14, 1.43] |
| 1pi, best of 1, test, GW | 3.19 [2.50, 3.92] | [2.33, 4.55] | [2.39, 4.08] |
| 1pi, best of 1, test, fixed | 2.46 [1.95, 3.01] | [1.88, 3.07] | [1.49, 3.72] |
| 1pi, best of 1, further, w1_degree | 0.74 [0.52, 0.97] | [0.52, 1.13] | [0.47, 1.04] |
| 1pi, best of 1, further, two_numbers | 0.82 [0.57, 1.08] | [0.50, 1.16] | [0.38, 1.40] |
| 1pi, best of 1, further, GW | 2.19 [1.83, 2.58] | [1.86, 3.41] | [1.51, 3.00] |
| 1pi, best of 1, further, fixed | 2.44 [2.08, 2.81] | [1.96, 2.80] | [1.51, 3.59] |
| 1pi, best of 3, test, w1_degree | 0.24 [0.10, 0.40] | [0.07, 0.50] | [0.07, 0.44] |
| 1pi, best of 3, test, two_numbers | 0.21 [0.07, 0.37] | [-0.01, 0.43] | [0.05, 0.36] |
| 1pi, best of 3, test, GW | 1.61 [1.23, 2.04] | [0.99, 2.35] | [1.00, 2.37] |
| 1pi, best of 3, test, fixed | 0.87 [0.69, 1.06] | [0.66, 1.34] | [0.60, 1.19] |
| 1pi, best of 3, further, w1_degree | 0.22 [0.15, 0.29] | [0.16, 0.43] | [0.12, 0.33] |
| 1pi, best of 3, further, two_numbers | 0.18 [0.08, 0.29] | [0.06, 0.34] | [0.03, 0.42] |
| 1pi, best of 3, further, GW | 1.30 [1.03, 1.59] | [0.99, 1.98] | [0.75, 2.16] |
| 1pi, best of 3, further, fixed | 1.03 [0.87, 1.19] | [0.79, 1.27] | [0.70, 1.51] |
| 2pi, best of 1, test, w1_degree | 0.61 [-0.60, 1.92] | [-0.42, 2.85] | [-0.14, 1.32] |
| 2pi, best of 1, test, two_numbers | 0.63 [-0.49, 1.70] | [-0.33, 3.57] | [-0.43, 1.64] |
| 2pi, best of 1, test, GW | 2.47 [1.16, 3.84] | [0.71, 4.50] | [0.97, 3.96] |
| 2pi, best of 1, test, fixed | 0.25 [-0.69, 1.05] | [-1.12, 1.29] | [-0.77, 1.33] |
| 2pi, best of 1, further, w1_degree | 1.32 [0.81, 1.85] | [0.67, 2.22] | [0.86, 1.83] |
| 2pi, best of 1, further, two_numbers | 2.18 [1.59, 2.78] | [1.29, 3.02] | [1.19, 3.13] |
| 2pi, best of 1, further, GW | 2.36 [1.80, 2.93] | [1.67, 3.31] | [1.63, 3.22] |
| 2pi, best of 1, further, fixed | 1.16 [0.75, 1.58] | [0.44, 1.54] | [0.53, 1.95] |
| 2pi, best of 3, test, w1_degree | 0.36 [0.06, 0.71] | [-0.03, 0.93] | [0.04, 0.75] |
| 2pi, best of 3, test, two_numbers | 0.40 [0.15, 0.67] | [-0.01, 0.75] | [0.18, 0.68] |
| 2pi, best of 3, test, GW | 1.37 [1.03, 1.71] | [0.62, 1.81] | [1.01, 1.79] |
| 2pi, best of 3, test, fixed | 0.82 [0.51, 1.16] | [0.14, 1.05] | [0.31, 1.52] |
| 2pi, best of 3, further, w1_degree | 0.39 [0.25, 0.55] | [0.21, 0.71] | [0.20, 0.65] |
| 2pi, best of 3, further, two_numbers | 0.70 [0.51, 0.89] | [0.32, 0.84] | [0.42, 0.99] |
| 2pi, best of 3, further, GW | 1.03 [0.82, 1.26] | [0.73, 1.46] | [0.71, 1.40] |
| 2pi, best of 3, further, fixed | 1.15 [0.95, 1.38] | [0.66, 1.27] | [0.77, 1.61] |
| 3pi, best of 1, test, w1_degree | 0.16 [-0.78, 1.08] | [-0.52, 3.00] | [-0.52, 0.81] |
| 3pi, best of 1, test, two_numbers | 1.16 [-0.15, 2.39] | [0.30, 4.07] | [0.36, 1.98] |
| 3pi, best of 1, test, GW | 3.12 [1.37, 4.96] | [0.77, 5.38] | [0.99, 5.45] |
| 3pi, best of 1, test, fixed | -0.85 [-1.99, 0.10] | [-2.26, 0.47] | [-2.29, 0.38] |
| 3pi, best of 1, further, w1_degree | 1.67 [1.10, 2.30] | [0.89, 2.74] | [1.01, 2.33] |
| 3pi, best of 1, further, two_numbers | 2.67 [2.00, 3.39] | [1.54, 3.58] | [1.42, 4.03] |
| 3pi, best of 1, further, GW | 2.11 [1.50, 2.79] | [1.31, 3.16] | [1.39, 2.96] |
| 3pi, best of 1, further, fixed | 0.36 [-0.01, 0.75] | [-0.51, 0.70] | [-0.38, 1.26] |
| 3pi, best of 3, test, w1_degree | 0.36 [0.01, 0.76] | [-0.08, 1.01] | [0.03, 0.75] |
| 3pi, best of 3, test, two_numbers | 0.76 [0.42, 1.11] | [0.11, 1.38] | [0.30, 1.34] |
| 3pi, best of 3, test, GW | 1.51 [1.04, 2.01] | [0.41, 2.20] | [0.99, 2.21] |
| 3pi, best of 3, test, fixed | 0.32 [0.03, 0.61] | [-0.41, 0.59] | [-0.05, 0.71] |
| 3pi, best of 3, further, w1_degree | 0.37 [0.19, 0.57] | [0.20, 0.85] | [0.14, 0.59] |
| 3pi, best of 3, further, two_numbers | 0.60 [0.38, 0.83] | [0.30, 0.93] | [0.20, 1.02] |
| 3pi, best of 3, further, GW | 0.78 [0.56, 1.00] | [0.51, 1.30] | [0.51, 1.06] |
| 3pi, best of 3, further, fixed | 0.66 [0.38, 0.97] | [0.16, 0.84] | [0.18, 1.35] |
