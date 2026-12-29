# Guide to the experiment

A laboratory holds pulses that were optimised for many arrangements of neutral atoms. A new arrangement arrives. **Which stored pulse should it get?** The project asks whether atom positions alone can answer, by comparing the local surroundings of the atoms with optimal transport.

**Idea.** We do not look for a guarantee on a given pulse. Local surroundings narrow the library to a few candidates, and we measure how good these are against simpler ways of choosing.

The experiment has six stages, plus the groundwork. Each guide says why the stage exists, what it does, how, what to watch out for, and how to reproduce it.

| Stage | Question | Status |
|---|---|---|
| [0. Groundwork](stage0_groundwork.md) | What is being measured, in which units, with which tools? | done |
| [1. Arrays](stage1_arrays.md) | Which geometries do we test on? | done |
| [2. Distances](stage2_distances.md) | How different are two arrays, from positions only? | done |
| [3. Outcomes](stage3_outcomes.md) | What really happens when a pulse is moved? | done |
| [4. Ranking](stage4_prediction.md) | Does a smaller distance mean a smaller loss? | done; test split opened once |
| [5. Choice](stage5_choice.md) | Which stored pulse should a new array get? | done; test split opened once |
| [6. Real data](stage6_real_data.md) | Do real atoms respond to their surroundings this way? | done |

## The idea in one picture

```
                    +--> 2. distances (positions only) ----+
 1. arrays ---------|                                      |--> 4. rank --> 5. choose
                    +--> 3. outcomes (simulation only) ----+

 6. real data: tests the assumption underneath, separately
```

Stages 2 and 3 never see each other's output. If the distance had been adjusted while looking at the losses, a good result in Stage 4 would mean nothing. There is one planned exception: the *choice of which pairs to tune* in Stage 3 uses D0, so that near and far pairs are both covered. It affects which pairs are measured, never the measurement.

![The question](../figures/motivation.png)

## What we found (test split)

![Test results](../figures/results_test.png)

- **Short pulses (π):** the nearest pulse is good enough on all 100 targets, and beats every rival.
- **Longer pulses (2π):** one pulse serves 89%, and its lead over simpler choices is within the uncertainty. On [200 further targets](fresh_targets.md) it serves 90% and simpler choices lose 1.2 to 2.2 points more. The best of three serves 99% and loses less than a fixed list of three. Six targets without a close source went badly wrong.
- **3π:** a generic pulse does at least as well as the nearest one. Three candidates still help a little.
- **Global structure adds nothing** to D0, and **certifying does not work**: a threshold covers 18% of pairs at π and 1% at 2π.
- **Once tuning is allowed**, a generic pulse is as good a start as the three nearest, and better than the single nearest at 2π.
- **Large arrays:** at 2π and 32 atoms or more, D0 does not beat a fixed list.

- **Real atoms:** the environment of an atom predicts its excitation better than its degree. The relevant neighbourhood does not grow with the sweep time, contrary to what we expected.

Exploration, not in the proposal: [a library that grows by itself](growing_library.md).

## Two splits, one of them locked

The 400 arrays form a **calibration** split and a **test** split of 200 each. All exploring, tuning of thresholds and choosing of methods happens on calibration. The test split was opened once, on 2026-12-28, with everything frozen. It cannot be used to judge any new idea, and neither can the 200 further targets in `data/fresh`. Scripts of Stages 4 and 5 refuse to touch it without `--open-test`, and record when it was opened.

## Run everything

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python scripts/generate_arrays.py       # Stage 1, seconds
.venv/bin/python scripts/run_stage3.py            # Stage 3, hours on a laptop; see its guide for Modal
.venv/bin/python scripts/run_stage2.py            # Stage 2, minutes
.venv/bin/python scripts/run_stage4.py            # Stage 4, calibration, seconds
.venv/bin/python scripts/run_stage4_extra.py      # Stage 4, new simulations, about 15 minutes
.venv/bin/python scripts/run_stage5.py            # Stage 5, calibration, 2 minutes
.venv/bin/python scripts/run_stage5_large.py      # Stage 5, large arrays, 4 minutes
.venv/bin/python scripts/plot_results.py          # the figure above; --split calibration for the other half
.venv/bin/python scripts/plot_concepts.py         # the question and the baselines, illustrated
.venv/bin/python scripts/fetch_stage6.py          # Stage 6, 475 MB of public data
.venv/bin/python scripts/run_stage6.py            # Stage 6, 2 minutes
.venv/bin/python -m pytest                        # checks of all of the above
```

Stages 2 and 3 only need Stage 1 and can run in either order. The C files need `clang`, and compile themselves on first use.
