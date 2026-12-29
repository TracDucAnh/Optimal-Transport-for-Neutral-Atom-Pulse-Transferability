# Stage 6. Real data

**Status: done. The locked shots were opened once, on 2026-12-28** (`data/stage6/locked_opened.json`; hashes in `frozen_before_locked.sha256`).

## Why

Everything so far is simulated. We know of no public data set with two geometries and an optimised pulse for each, so moving a pulse cannot be validated on hardware here, and the paper will not claim it. What public data can test is the mechanism underneath: **does an atom's surrounding determine its response, and does the needed surrounding grow with the length of the pulse?** If the first fails on a real machine, D0 has no basis there.

## Data

Kim *et al.*, Scientific Data 11, 111 (2024). Rydberg atoms on 11 × 18 sites, 6 µm apart. Each site is filled with a probability of about one half, so **every shot is a new array under the same pulse**, read out site by site.

| Experiments | What varies | Use |
|---|---|---|
| 1–18 | sweep time 0.1 to 5 µs, same detuning range | everything below |
| 5, 10, 11 | 0.5, 1.0, 1.5 µs (33 000, 30 000, 26 500 shots) | closest to our π, 2π, 3π |
| 19–45 | detuning range | only if the first part works |

- Digitised data: figshare 23828004, `Exp1.mat` to `Exp18.mat` (about 400 MB) and the calibration files. The raw images and the 3 GB of graph tables are not needed.
- In a file, the first photo gives the filled sites; the second gives 1 for an atom still there (ground state) and 0 for a lost one (excited, or lost by error).

## Method

1. Split the shots of each experiment: 60% to learn, 20% to choose parameters, 20% locked.
2. Predict the chance that an atom is excited from its environment, for m = 1, 2, 3, 4, 6, 9, 13. On a grid two environments are either congruent or clearly different, so we take the observed rate of the same environment (up to the symmetries of the square) in other shots, shrunk towards the rate for smaller m. This replaced the planned average over similar environments, before any outcome was seen.
3. Rivals: the mean of the row, the degree of the atom, and its site on the grid.
4. Every predictor gets the same second layer: one offset per site and one slope per row. It absorbs detection errors (7–12%) and the Rabi frequency of each row (0.86–1.41 MHz).
5. Pairs of shots: does the difference in mean excitation grow with D0, once counting noise is removed?
6. Intervals resample shots, never atoms.

## What the locked shots say

![Results](../figures/stage6.png)

| | Value | 95% interval |
|---|---|---|
| m = 6 minus degree only, at 1.0 µs | +18.9 millibits per atom (48.7 against 29.8) | 18.3 to 19.5 |
| atoms for 90% of the gain, 5 µs minus 0.5 µs | −1.5 (3.9 against 5.4) | −1.6 to −1.4 |
| rank correlation of D0 with the difference in excited share, 1.0 µs | 0.21 | |

- The environment predicts better than the degree at all 18 sweep times. The gain is about 5% of the total uncertainty of 0.93 bits per atom; most of the rest is the randomness of a single readout.
- We had expected the needed neighbourhood to **grow** with the sweep time. It shrinks. Slower sweeps follow the ground state more closely and leave noise more time to act; these data do not separate the two. So the experiment does not explain why long pulses transfer worse in our simulations.
- Both comparisons were named before the locked shots were opened.

## After opening: why does the neighbourhood shrink?

Exploratory. The finding goes against the usual picture, in which slower sweeps let correlations spread further (Keesling *et al.* 2019).

- **The mean hides it.** From 1.5 to 5 µs the gain halves (53 to 26 millibits) while the share of lost atoms stays at 36 to 38%.
- **Not a weaker signal, not fewer shots** (`check_stage6_reach.py`, choosing part). With equal numbers of learning shots the size still falls from 5.3 to 3.9. Fast sweeps whose outcomes are replaced at random until their gain is that of 5 µs still need 5.0 to 5.2 atoms. Experiments 5 and 10 to 18 share one set of detection errors.
- **Not ideal dynamics** (`check_stage6_model.py`, 12 atoms, the pulse of the paper). Without noise the dependence on far atoms grows with the sweep time.
- **Hypothesis:** noise during the sweep erases the influence of distant atoms first. With phase noise of 1 µs⁻¹ on each atom, the explained variance falls to a third between 1.5 and 5 µs and the share of the nearest atoms rises again. The rate is assumed (0.3 and 1 were tried; 0.3 does not show it clearly), the size in the model stays larger than the measured one, and the excited share of the model falls while the measured one does not.
- **Not excluded:** the estimator sees at most about 9 atoms, because larger environments hardly repeat. Dependence on atoms further away would look like lost information. In the noiseless model, however, the neighbourhood also grows when only nine atoms are counted (three atoms hold 60% of that part at 0.5 µs, 27% at 5 µs), so this alone would not make the measured size shrink. Repeating the same arrays at several sweep times would tell the two apart: the variance between arrays falls if noise erases the influence, and grows if it moves outwards.

## Reproduce

```bash
.venv/bin/python scripts/fetch_stage6.py                    # 475 MB, checked against MD5
.venv/bin/python scripts/run_stage6.py                      # choosing part, 2 minutes; writes frozen6.json
.venv/bin/python scripts/run_stage6.py --open-locked        # locked part, already opened
.venv/bin/python scripts/run_stage6_pairs.py --exp 10 --open-locked   # also 5 and 16
.venv/bin/python scripts/plot_stage6.py
.venv/bin/python scripts/check_stage6_reach.py              # 3 minutes, exploratory
.venv/bin/python scripts/check_stage6_model.py              # 8 minutes, no measured data
.venv/bin/python -m pytest tests/test_grid.py
```

## Watch out

- **The released file of experiment 18 ends with 5000 copies**: its last 5000 shots repeat the 5000 before, camera data included. Left in, they put the same shots into learning and judging, and made the needed neighbourhood at 5 µs look like 12 atoms instead of 4. Experiment 11 ends with 310 empty shots. `split` removes both.
- Detection errors look like a failure of the idea if they are left out of the model.
- Rows differ in Rabi frequency, so Rb differs too. Rescale lengths per row, and check that the environment does not merely stand in for the position on the grid.
- One shot gives one bit per atom. Compare log losses between methods, not with zero.
- The spacing is fixed and the sweeps are not optimised: nothing here says anything about losses on reuse.
- figshare shows **no licence** for the digitised data. Settle this before redistributing any of it.
- The files come from outside: keep them in their own folder. Do not open the pickled graph tables, because loading a pickle can run code.
- A second source, Pasqal runs with the same pulses on many graphs, depends on what is released.

## A separate question that needs new arrays

One pulse failed at 2π where the nearest source was far. A repair was tried on 200 new arrays, see [further targets](fresh_targets.md). This is not part of Stage 6.
