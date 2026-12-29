# Further targets: 200 new arrays

**Why.** The test split left one comparison open: at 2π the lead of D0 with a single pulse was within the uncertainty. It also suggested a rule (take a second candidate when the nearest source is far) that needs arrays nobody has looked at.

## How

1. New pool with seed 2027, 200 targets of 8 to 14 atoms, in the same class proportions. None is within D0 = 0.1 of an old *target*, because the generic pulse, the fixed list and the limit D0 > 1 were chosen on those. Closeness to old *sources* is not limited: that is what the library is for.
2. Every target is judged with each of the two stored libraries (100 sources each) and the two are averaged.
3. Arrays, distances, lists, limit and analysis code were frozen before any simulation (`data/fresh/frozen_before_outcomes.sha256`).
4. Simulation on Modal, detached: 600 jobs, about $0.21, under 6 minutes.

## Results

Extra mean loss over D0, in percentage points with 95% intervals. Positive favours D0.

| | π | 2π | 3π |
|---|---|---|---|
| one pulse, two numbers | +0.8 [0.6, 1.1] | +2.2 [1.6, 2.8] | +2.7 [2.0, 3.4] |
| one pulse, W1 of degrees | +0.7 [0.5, 1.0] | +1.3 [0.8, 1.9] | +1.7 [1.1, 2.3] |
| one pulse, GW | +2.2 [1.8, 2.6] | +2.4 [1.8, 2.9] | +2.1 [1.5, 2.8] |
| one pulse, generic | +2.4 [2.1, 2.8] | +1.2 [0.7, 1.6] | +0.4 [-0.0, 0.7] |
| best of three, two numbers | +0.2 [0.1, 0.3] | +0.7 [0.5, 0.9] | +0.6 [0.4, 0.8] |
| best of three, W1 of degrees | +0.2 [0.1, 0.3] | +0.4 [0.3, 0.6] | +0.4 [0.2, 0.6] |
| best of three, fixed list | +1.0 [0.9, 1.2] | +1.2 [0.9, 1.4] | +0.7 [0.4, 1.0] |

- **One pulse at 2π:** D0 serves 90%, W1 80%, two numbers 72%, the generic pulse 83%. On the test split the same differences were 0.6, 0.6 and 0.3 with wide intervals; report both sets.
- **Second candidate at 2π:** the rule gives 1.62%, the same number of extra tries at random 1.74%, a difference of 0.12 [0.00, 0.25]. Always one gives 1.91%, always two 1.11%. The effect is small.

`check_fresh.py`, written after seeing the results and so exploratory: the answers hold in each library, with the old mix of sizes, and when sources are resampled too. **Limit:** on targets with no source closer than D0 = 0.3, the lead over the generic pulse is 0.4 [−0.1, 0.8] at 2π and −0.4 [−0.8, 0.0] at 3π.

## Reproduce

```bash
.venv/bin/python scripts/run_fresh.py make             # 18 minutes, positions only
.venv/bin/modal deploy scripts/modal_fresh.py          # MODAL_PROFILE as in Stage 3
.venv/bin/modal run scripts/modal_fresh.py::submit     # detached; --budget 1.0 by default
.venv/bin/modal run scripts/modal_fresh.py::fetch
.venv/bin/python scripts/run_fresh.py judge
.venv/bin/python scripts/check_fresh.py
```

## Watch out

- These targets are now seen, like the test split. A new idea needs new arrays again.
- The new set has more small arrays than the old targets (a quarter for each size). Weighting to the old mix does not change the picture.
- The two libraries are the old ones, so this says nothing new about how a library should be built.
