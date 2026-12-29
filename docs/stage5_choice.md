# Stage 5. Which stored pulse should a new array get?

## Why

A laboratory holds many pulses. For a new array it does not need to know whether one *given* pulse is safe. It needs to know which one to take. That is an easier question for a distance: it only has to put a good source first, not to be right about every pair. This is the main contribution of the proposal.

## What

A **chooser** orders the 100 sources for a target, without running anything on the target. Three questions follow.

1. **One pulse.** How much does the first choice lose?
2. **A short list.** Try the first k pulses on the target and keep the best. This costs k evaluations.
3. **Choose, then tune.** How many evaluations until the target is reached, and how often is it never reached?

| Chooser | Uses |
|---|---|
| D0 | the distance under test |
| two numbers, W1 of degrees, GW | other geometry |
| generic pulse | nothing: one pulse with the smallest mean loss, the same for everybody |
| fixed list | nothing: the generic pulse, then the pulses that help most when added |
| random source | nothing |

![Baselines](../figures/baselines.png)

## How

- **The fixed list is the fair rival of a short list.** Trying three pulses helps anyone. A list picked per target must beat the best list that is the same for everybody.
- **Rivals never see the target.** On calibration, the generic pulse and the fixed list are made without the target they are judged on. On the test split they come from calibration.
- **No easy wins.** The choice is repeated without relatives and near twins (D0 < 0.3), with other families only, and with other classes only.
- **Counting.** An evaluation is one score with its gradient. Candidates count one each. Tuning continues from the best of them.
- **Intervals** resample the targets, for this library.
- **Large targets** (16, 32, 64 atoms) are new arrays in neither split, scored in pieces of 10 atoms.

## What the test says

![Results](../figures/results_test.png)

Extra mean loss of each rival over D0 at 2π, in percentage points. An interval that contains zero leaves the order open:

| Choice | Rival | Calibration | Test |
|---|---|---|---|
| One pulse | two numbers | 2.1 [1.3, 3.1] | 0.6 [−0.5, 1.7] |
| | W1 of degrees | 1.5 [0.6, 2.5] | 0.6 [−0.6, 1.9] |
| | generic pulse | 1.4 [0.9, 1.9] | 0.3 [−0.7, 1.1] |
| Best of three | fixed list | 0.8 [0.5, 1.1] | 0.8 [0.5, 1.2] |
| | two numbers | 0.6 [0.3, 0.9] | 0.4 [0.2, 0.7] |

Share of test targets that lose at most 5%:

| | π | 2π | 3π |
|---|---|---|---|
| nearest by D0 | **100%** | **89%** | 85% |
| nearest by W1 of degrees | 96% | 84% | 80% |
| nearest by two numbers | 97% | 79% | 67% |
| one generic pulse | 83% | 88% | **94%** |
| random source | 58% | 53% | 48% |
| best of the 3 nearest | **100%** | **99%** | **98%** |
| best of a fixed list of 3 | 100% | 95% | 97% |

**Where one pulse goes wrong at 2π** (looked at afterwards, so an observation, not a tested rule). D0 beats the generic pulse on 70 of 100 targets, but six targets lose 11 to 27%. None of the six had a source closer than D0 = 1, and four took the pulse of the same source, `triangular-076`. A rule such as "take a second candidate when the nearest source is far" was then tried on [new arrays](fresh_targets.md): it helps a little.

**Tuning** at 2π: 1.1 evaluations from the best of the three nearest, 1.2 from the generic pulse, 2.6 from the single nearest, 6.2 from a random source, 29 from a random pulse.

## What calibration said

![Calibration](../figures/results_calibration.png)

Share of targets that lose at most 5%:

| | π | 2π | 3π |
|---|---|---|---|
| nearest by D0 | **99%** | **92%** | **82%** |
| nearest by W1 of degrees | 91% | 77% | 73% |
| nearest by two numbers | 95% | 70% | 61% |
| one generic pulse | 81% | 79% | 79% |
| random source | 58% | 47% | 45% |
| best of the 3 nearest | **100%** | **99%** | **93%** |
| best of a fixed list of 3 | 97% | 97% | 96% |

- **One pulse:** at π and 2π, D0 has a lower mean loss than every rival, with intervals that exclude zero. At 3π it does not clearly beat the generic pulse.
- **Short list of three:** the mean loss is 0.3, 1.0 and 1.6%, against 1.4, 1.8 and 1.9% for the fixed list. The gap in served targets is small at 5% and larger at 2% (88% against 73% at 2π). At 3π the fixed list serves slightly more targets at 5%.
- **Tuning:** at 2π, 1.6 evaluations from the nearest pulse, 5.4 from a random source, 29 from a random pulse. But 1.3 from the generic pulse: once tuning is allowed, choosing by D0 no longer helps at 5%.
- **Large arrays:** at π the lead holds up to 64 atoms. At 2π it holds at 16 atoms with a short list. From 32 atoms on, D0 does not beat the fixed list, and a list made on arrays of the same size is better.

## What was dropped, and why

The first plan was a rule for each pair: reuse if D0 is below a threshold, otherwise tune, otherwise restart. On calibration the threshold covers 17% of the pairs at π and 1% at 2π (goal: 25%), and saves almost no evaluations (12.0 against 12.1 at 2π). The proposal reports this in one paragraph. The code remains as a side analysis, `scripts/run_decision_rule.py`.

## Reproduce

```bash
.venv/bin/python scripts/run_stage5.py              # 2 minutes the first time, then seconds
.venv/bin/python scripts/run_stage5_large.py        # 4 minutes the first time; needs run_stage4_extra.py size
.venv/bin/python scripts/run_decision_rule.py       # the dropped rule, seconds
.venv/bin/python scripts/plot_results.py            # test figure; --split calibration for the other
.venv/bin/python scripts/plot_concepts.py           # what each baseline looks at
.venv/bin/python -m pytest tests/test_evaluate.py
```

| File in `data/stage5/` | Content |
|---|---|
| `results_calibration.json`, `results_test.json` | everything above |
| `frozen5.json` | the fixed list per duration, for the test split |
| `large_calibration.json` | large targets |
| `tune/`, `large/` | tuning runs that Stage 3 does not hold |

For the test split see [Stage 4](stage4_prediction.md#the-test-split).

## Watch out

- The idea of choosing came **after** seeing calibration. On the test split the lead is clear for a short list of three, but not for a single pulse at 2π; there the [further targets](fresh_targets.md) show it.
- "Served" assumes that the best score is known. A user would not know it and would stop by other means. All choosers share this advantage.
- The library is diverse by construction. One that grew by chance may serve worse. With 10 pulses, 76% are served at 2π.
- The reference of a large array comes from 8 starts, so its losses are slightly less certain.
