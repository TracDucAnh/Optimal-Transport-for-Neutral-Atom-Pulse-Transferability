# Stage 4. Does a smaller distance mean a smaller loss?

## Why

Here the two lanes meet for the first time. A distance is useful only if small values mean "the pulse can be reused". It is *interesting* only if it knows something that simpler numbers do not. Stage 5 then asks what the ranking is good for.

## What

**The hardest case.** Look-alike pairs at 2π: source and target agree in mean degree and in nearest-neighbour distance, so the two simplest numbers have nothing left to say, yet reuse fails for about a third. Two comparisons follow:

1. D0 against the two-number rule: do distributions matter, beyond averages?
2. D0 against `w1_degree`: does the full surrounding matter, beyond the distribution of one number?

If D0 loses the second, the full surrounding is not needed to rank look-alikes, and the paper says so.

**Measures**

- **AUC**: the chance that a reusable pair has a smaller distance than a non-reusable one. 0.5 is guessing.
- **Threshold, false reuse against coverage** (reported as a negative result): among pairs we would call reusable, how many are not, and how many pairs do we call at all? This is what a user cares about.
- **Spearman's ρ** between distance and loss.

**Around it**

| Check | Question |
|---|---|
| by class | is the average hiding a class where it fails? |
| class left out | does a threshold work for shapes never seen? |
| ablations | environment size, weights, α, partial matching |
| 14 atoms | does it hold for the largest exact targets? |
| `size` | targets of 16, 32, 64 atoms |
| `noise` | dephasing, laser noise, position errors |
| `source` | would another, equally good pulse of A change the decision? |

## How

**Intervals resample arrays, never pairs.** One hundred sources and one hundred targets give 10 000 pairs, but not 10 000 independent facts: one odd target affects 100 pairs at once. Resampling pairs would give intervals that are far too narrow.

**Threshold.** δ is the largest distance for which at least 90% of the pairs up to δ are reusable. On calibration it is fitted on half of the arrays and judged on the other half, over 200 random halves. Judging it on the same pairs would flatter it.

**Larger arrays** cannot be simulated exactly. Each atom is simulated with its 9 nearest neighbours, and the central scores are averaged. We measure the error in two ways: against exact simulation at 12 and 14 atoms, and by repeating with pieces of 12.

**Noise** is drawn once per shot, 40 shots: a detuning for each atom (0.1 Ω_max, thermal motion), one for the laser (0.05 Ω_max), a 3% error of the drive, and a 0.1 µm displacement of each atom. These sizes are our assumptions, not measurements.

## Reproduce

```bash
.venv/bin/python scripts/run_stage4.py              # about 10 seconds
.venv/bin/python scripts/run_stage4_extra.py        # about 15 minutes on 6 cores; or name parts: source noise size
.venv/bin/python -m pytest tests/test_evaluate.py
```

Results: `data/stage4/results_calibration.json`, `extra_calibration.json`, and `frozen.json` with the thresholds and spreads.

## What calibration says (5% tolerated loss)

| AUC | π, all | π, look-alikes | 2π, all | 2π, look-alikes |
|---|---|---|---|---|
| D0 | 0.81 | **0.81** | 0.67 | **0.66** |
| two-number rule | 0.82 | 0.47 | 0.66 | 0.49 |
| W1 of degrees | 0.77 | 0.55 | 0.65 | 0.62 |
| GW | 0.55 | 0.70 | 0.59 | 0.63 |
| FGW, α = 0.5 | 0.81 | 0.81 | 0.66 | 0.66 |

- First planned comparison at 2π: +0.17 [+0.05, +0.29]. Second: +0.05 [−0.06, +0.15], still open.
- On held-out halves the rule is right in 89% (π) and 86% (2π) of its reuse decisions, but covers only 17% and 1% of the pairs.
- Small environments do at least as well: m = 3 reaches 0.92 and 0.71 on look-alikes. We keep m = 6, because it was fixed in advance.
- Larger arrays: AUC 0.79 to 0.82 at π, 0.66 to 0.70 at 2π, no better than the two-number rule. Pieces of 12 atoms change up to 9% of the decisions at π and 15% at 2π.
- Noise changes 2 to 3% of the decisions. Another near-best pulse of A (within 1%, chosen as different as possible) changes 10% at π and 20% at 2π.

## The test split

It was opened **once**, on 2026-12-28 (log: `data/stage4/test_opened.json`). Hashes of the code, the data and the frozen numbers from just before are in `data/stage4/frozen_before_test.sha256`. The commands were:

```bash
.venv/bin/python scripts/run_stage4.py --split test --open-test
.venv/bin/python scripts/run_stage5.py --split test --open-test
```

They use the numbers in `frozen.json` and `frozen5.json` without refitting. Running them again gives the same numbers, but no new idea may be judged on this split.

| AUC on the test split | π, all | π, look-alikes | 2π, all | 2π, look-alikes |
|---|---|---|---|---|
| D0 | 0.81 | **0.79** | 0.67 | **0.68** |
| two-number rule | 0.82 | 0.51 | 0.67 | 0.55 |
| W1 of degrees | 0.77 | 0.52 | 0.67 | 0.65 |
| GW | 0.57 | 0.63 | 0.58 | 0.65 |

On look-alikes at 2π, D0 leads the two-number rule by 0.14 [0.03, 0.26], but not W1 of degrees (0.03 [−0.07, 0.15]). The threshold covers 18% of the pairs at π and 1% at 2π.

Two comparisons at 2π were named before the test as the ones to look at first:

1. The pulse chosen by D0 has a lower mean loss than the one chosen by the two-number rule, by W1 of degrees, and than the generic pulse.
2. The best of the three nearest pulses has a lower mean loss than the best of the fixed list of three, and than the best three of the two-number rule.

On the test split the first difference is within the uncertainty, the second is not. See [Stage 5](stage5_choice.md#what-the-test-says).

## Watch out

- Many signals are compared on calibration, so the best of them is partly lucky. The claims of the paper rest on the comparisons for choosing a pulse, see above.
- A signal can have a good AUC and a poor rule: AUC averages over all distances, the rule lives at the small end.
- In the `size` test the best pulse of a large array comes from 8 starts, 4 of them transferred, so its reference is slightly less certain.
