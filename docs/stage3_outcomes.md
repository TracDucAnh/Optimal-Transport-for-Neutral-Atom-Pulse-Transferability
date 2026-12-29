# Stage 3. Outcomes

## Why

To judge a prediction we need the truth: what happens when a pulse tuned on A is applied to B, and how much tuning repairs it. This stage produces that truth by simulation. It is the expensive part, so it stores everything needed to ask new questions later without simulating again.

## What

For each of the three durations:

- the best pulse found for each of the 400 arrays;
- the loss for all 100 × 100 source–target pairs of each split;
- a full tuning run for 60 sources per target;
- 100 pairs of equal size in the test split, run in the opposite direction as well.

## How

1. **Best pulse.** 16 random starts, each up to 150 evaluations of an L-BFGS-B optimiser with exact gradients. If fewer than 3 starts agree within 1%, 32 more are run. An array that still disagrees is flagged; none was.
2. **Pairs to tune.** For every target: all *look-alikes* (mean degree within 0.3, nearest-neighbour distance within 0.05 Rb), sources of the same family up to 30, then sources spread evenly over D0 up to 60.
3. **Transfer.** Score the pulse of A on B, then keep optimising from it.
4. **Reference.** The best pulse of B is the best of its own starts *and* of all runs that began from a transferred pulse. Without the second part a loss could come out negative.
5. **Label** (used only by the dropped decision rule, see [Stage 5](stage5_choice.md)), for a tolerated loss τ of 5% (and 2%):
   - *reuse* if the loss is at most τ;
   - else *tune* if tuning reaches the target and costs less than a fresh start;
   - else *restart*.

## The solver

`evolve.c` applies the drive and the interactions in turn, in small steps (Strang splitting). The interactions are treated exactly however strong they are, so the step size does not have to shrink for close atoms. One backward sweep gives the gradient. It agrees with an independent Runge–Kutta integration in the tests.

## Reproduce

On a laptop (about 14 core-hours, resumes if stopped):

```bash
.venv/bin/python scripts/run_stage3.py --workers 6
```

On Modal, detached, so the computer can be switched off (took minutes and cost under $1):

```bash
export MODAL_PROFILE=<your profile>
.venv/bin/modal deploy scripts/modal_stage3.py
.venv/bin/modal run scripts/modal_stage3.py::submit
.venv/bin/modal run scripts/modal_stage3.py::fetch      # progress, then download
```

Then check the result. This looks at data quality everywhere, but at outcomes only on calibration:

```bash
.venv/bin/python scripts/check_stage3.py
```

| File in `data/stage3/` | Content |
|---|---|
| `{1,2,3}pi/opt_<id>.npz` | all starts, final pulses, scores, score at every evaluation |
| `{1,2,3}pi/transfer_<id>.npz` | reuse scores and tuning runs on that target |
| `outcomes_{1,2,3}pi.jsonl` | one line per pair: loss, costs, label |

## Watch out

- **"Restart" depends on how its cost is counted.** The proposal charges all evaluations of the 16 starts, divided by the number of successes (`k_new`). Tuning stops as soon as the target is reached. That favours tuning. `k_new_hit` stops successful starts at the target too, for a fair comparison. The side analysis `run_decision_rule.py` reports both.
- Two different pulses can be equally good. The distance between pulses is therefore never used as a label.
- Labels are derived from the stored runs. A new tolerance or cost rule needs no new simulation.
