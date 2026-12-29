# Stage 2. Distances

## Why

We want one number that says how different two arrays are *for a pulse*, computed before any simulation. The proposal argues for comparing local surroundings. That claim means little unless serious rivals run on the same pairs: distances that look at global shape, distances that combine both, and simple averages anyone could compute in a minute.

## What

For each split, all 100 × 100 source–target pairs, and for each pair the signals below. Only positions are used. No pulse and no score enters.

| Signal | Compares | Why it is here |
|---|---|---|
| `D0` | mixtures of local surroundings | **the method under test** |
| `GW` | global structure only | is overall shape enough? |
| `FGW_0.25`, `_0.5`, `_0.75` | surroundings and global structure | does shape add anything? |
| `PFGW_0.9`, `_0.8` | the same, moving only 90% or 80% of the atoms | does leaving atoms out help? |
| `mean_degree`, `nn_distance` | one average each | the cheapest signals; together they form the *two-number rule* |
| `w1_degree`, `w1_nn_distance`, `w1_couplings` | distributions of one number | are distributions enough, without full surroundings? |
| `D0_m3` … `D0_m9` | surroundings of 3 to 9 atoms | how far must we look? (`D0` uses 6) |
| `D0_weight_one`, `D0_weight_centre` | other weights inside a surrounding | does the weight matter? |

## How D0 works

1. The **environment** of an atom is the atom with its 5 nearest neighbours, written as a small table of couplings K. If several atoms tie for the last place, the atom's mass is shared equally among the choices.
2. The **cost** between two environments is the smallest total change of couplings over all ways of matching the neighbours, with the central atoms matched to each other. Pairs count more when they involve strong couplings to the centre.
3. An array becomes a **mixture** of its environments. D0 is the cheapest way of turning one mixture into the other: an optimal transport problem, solved exactly.

Step 2 is a search over all matchings. `envcost.c` does it by depth-first search and abandons a branch as soon as it cannot win. The result is exact.

GW, FGW and partial FGW are different: their problems have many local optima. We keep the best of 200 starts for GW, 20 for FGW and 10 for partial FGW, always including the plan found by D0. With few starts GW is overestimated, which would make a rival look worse than it is.

## What a plan looks like

![Transport plans](../figures/transport_plans.png)

Source atoms are blue, target atoms green, and darker means a higher degree. A line joins matched atoms; its width is the mass moved, its colour the cost of that match. Compare the second and third column. GW gives both pairs almost the same value (0.145 and 0.144), yet reuse loses 0.1% in one and 27% in the other. D0 separates them (0.49 and 2.01): in the second column squares go to squares and pairs to pairs at almost no cost. These three pairs were picked by hand as illustrations; Stage 4 has the statistics.

The couplings behind these numbers, exact for every pair of atoms:

![Interactions](../figures/interactions.png)

## Reproduce

```bash
.venv/bin/python scripts/run_stage2.py          # about 14 minutes on 6 cores of an Apple M2; resumes if stopped
.venv/bin/python scripts/plot_transport.py       # the two figures above
.venv/bin/python -m pytest tests/test_transport.py
```

The result is `data/stage2/distances.npz`, one (target, source) matrix per split and signal:

```python
import numpy as np
z = np.load("data/stage2/distances.npz")
z["calibration/D0"][t, s]      # target z["calibration/targets"][t], source z["calibration/sources"][s]
```

The tests check statements the proposal proves: simple descriptors never exceed D0, FGW is never below (1−α)·D0, and a rotated and relabelled array has distance zero.

## Watch out

- The proposal does not fix α or the moved mass. We compute a few values and treat them as ablations. The headline method, D0 with m = 6, was fixed before these data existed.
- Arrays with fewer than m atoms are filled up with atoms infinitely far away.
- For FGW, the cost between two *atoms* with tied environments is itself a small transport problem. With α = 0 this gives a value slightly above D0, never below.
- GW is reported as the squared distance. Taking the root would change no ranking.
- Adding a signal: extend `compare` and the name lists in `transport.py`, delete `data/stage2/rows/`, run again.
