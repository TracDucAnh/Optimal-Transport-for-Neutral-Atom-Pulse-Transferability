# A library that grows by itself (exploration)

**Status: exploratory, 2026-12-29.** Everything here uses the 600 arrays whose outcomes had already been seen. It is not in the proposal, and a claim would need new arrays with the rule fixed first.

**Questions.** Our libraries were built to be diverse. Does the choice by D0 survive a lopsided library? And does D0 tell when a new pulse should be optimised?

## How

- Every one of the 600 best pulses is scored on every array (`modal_cross.py`, about $0.05). Scores equal those of Stage 3 to rounding.
- A stream is 100 arrays in order. The library starts empty. Each array is either optimised, and its pulse stored, or gets a stored pulse.
- Streams: *mixed* (random), *focused* (two families give 60%), *shift* (one class, then another), *growing* (small arrays first). 300 streams of each.
- Policies are compared at the same number of optimisations. Optimised arrays count with their own loss, about zero.
- "Same times, another stream" optimises when D0 would have done so in a different stream: the same number and rhythm, without knowing which array needs it.
- Intervals leave out one tenth of the arrays at a time.

## Results at 2π

Mean loss (%) with 20 optimisations out of 100, and the difference to the D0 rule in points:

| Policy | mixed | focused | shift |
|---|---|---|---|
| optimise when D0 to the nearest is large | 2.81 | 2.33 | 2.06 |
| optimise the first 20, then nearest by D0 | 2.35, −0.5 [−0.8, −0.2] | 1.96, −0.4 [−0.7, 0.0] | 3.26, +1.2 [0.7, 1.7] |
| optimise the first 20, then their best generic pulse | 2.74, −0.1 [−0.4, 0.2] | 2.63, +0.3 [0.1, 0.5] | 3.40, +1.3 [0.8, 1.8] |
| same times, another stream | 2.76, 0.0 [−0.4, 0.3] | 2.36, 0.0 [−0.3, 0.4] | 2.35, +0.3 [−0.1, 0.7] |
| large by the two-number rule | 3.57, +0.8 [0.3, 1.2] | 2.81, +0.5 [0.1, 0.9] | 2.39, +0.3 [0.0, 0.7] |
| ceiling (knows the loss) | 1.46 | 1.22 | 1.02 |

- **When to add a pulse.** While the arrays keep coming from the same mix, optimising the first ones is as good or better. *Growing* behaves like *mixed*. D0 as a trigger pays when the kind of array changes. Its knowledge of *which* array needs a pulse is worth little at 20 optimisations, and 0.2 to 0.4 points at 50.
- **Which stored pulse to take.** After the same first 20 optimisations, choosing by D0 beats choosing by two numbers by about 1 point in mixed streams, and beats their generic pulse by 0.4.

**Fixed library of 50 from one class**, 2π, mean loss (%):

| Targets | D0 | two numbers | generic of that library |
|---|---|---|---|
| same class | 1.15 | 2.36 | 2.43 |
| other classes | 4.95 | 5.45 | 4.67 |

With a mixed library of 50, D0 loses 2.1% and the generic pulse 3.2%. So the choice needs a library that holds the kind of array at hand. At 3π the generic pulse is better outside the class (3.6 against 5.5).

## Reproduce

```bash
.venv/bin/modal deploy scripts/modal_cross.py
.venv/bin/modal run scripts/modal_cross.py::submit       # detached
.venv/bin/modal run scripts/modal_cross.py::fetch
.venv/bin/python scripts/run_stream.py --streams 300     # about 100 s; data/stream/explore.json
.venv/bin/python -m pytest tests/test_stream.py
```

## Watch out

- "Optimise the first ones" knows the number of optimisations it may spend, and streams stop at 100. A longer stream has not been tried.
- The threshold is swept to reach each number of optimisations. A user would have to fix it: at 2π, D0 > 1 means 42 optimisations in a mixed stream and 28 in a shifting one.
