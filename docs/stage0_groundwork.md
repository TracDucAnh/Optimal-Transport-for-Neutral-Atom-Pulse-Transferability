# Stage 0. Groundwork

## Why

Before comparing anything, four things must be fixed: what a pulse is, what makes it good, what using a stored pulse costs, and in which units we speak. Everything later rests on these choices.

## What happens in the machine

Atoms sit at chosen positions in a plane. A laser drives all of them at once towards an excited (Rydberg) state. Two excited atoms repel, and the repulsion grows as distance to the power −6. Atoms closer than the **blockade radius** Rb can hardly be excited together. So positions decide who blocks whom, and the pulse decides what the atoms do about it.

- **Pulse.** Two curves over time: the drive strength Ω(t), between 0 and Ω_max, and the detuning Δ(t). The proposal asks for nine free parameters but does not list them. We use 4 points for Ω (zero at both ends) and 5 points for Δ within ±4 Ω_max, joined by straight lines.
- **Score F.** Average number of excited atoms, minus a penalty for pairs that are both excited although too close. The penalty weight falls smoothly from 1 at 0.83 Rb to 0 at 1.2 Rb. The smooth fall matters: with a sharp edge, two nearly identical arrays could get very different scores.
- **Loss** of a stored pulse on a new array. `1 − F_B(pulse of A) / F_B(best pulse of B)`.

## The idea to be tested

A short pulse lets an atom feel only its neighbours. The score is an average over atoms. So two arrays should respond alike if they contain the same *mixture of local surroundings*, whatever their overall shape. The proposal proves a bound of this kind. It does not prove that the resulting distance is a *useful predictor*. That is an empirical question, and the reason for the experiment.

## Units

| Quantity | Unit | In the lab |
|---|---|---|
| length | blockade radius Rb | 7.2 µm |
| energy, frequency | Ω_max | 2π × 1 MHz |
| time | 1/Ω_max | 0.16 µs |

Pulse durations are Ω_max·T = π, 2π, 3π, that is 0.5, 1 and 1.5 µs. In the code they are called `turns` 1, 2, 3 and files are named `1pi`, `2pi`, `3pi`.

Couplings enter the distances as `K = V/(1+V)`, which is near 1 for a blockaded pair and near 0 for a distant one. V itself explodes at short distance although the physics saturates there; K saturates too.

## Where it lives

| File | Role |
|---|---|
| `atomarrays/geometry.py` | units, device limits, K, degree |
| `atomarrays/simulate.py`, `evolve.c` | pulse, score, exact gradient, optimiser |
| `atomarrays/native.py` | compiles the C files on first use |

## Watch out

- **Degree** always means the continuous sum of K over the other atoms, not a count of bonds.
- The simulation is noiseless and exact up to the time step. The time-step error at an optimised pulse is at most 0.03%.
- The older pilot numbers in the proposal come from earlier code. Its pulse shape is not recorded, so compare trends with it, not decimals.
