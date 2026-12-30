# Choosing Stored Pulses for New Neutral-Atom Arrays by Optimal Transport: code and data

Given a library of pulses, each optimized for one neutral-atom array, which pulse should a new array get? The code compares the local surroundings of the atoms of two arrays by optimal transport, using positions only, and tests this choice in exact simulation.

| Folder | Content |
|---|---|
| `atomarrays/` | arrays, distances, pulse optimization, choosers |
| `scripts/` | one script per step |
| `data/` | arrays, distances, simulation results |
| `short_paper/results/`, `figures/`, `tables/` | every result of the paper, its figures and tables |
| `figures/`, `docs/` | a guide to each stage, with its figures |
| `project_page/` | one offline HTML page with an interactive demo (`index.html`) |
| `tests/`, `validation/` | tests, and a second implementation as a check |

## Setup

Python 3.12 and the C compiler `clang` (macOS: `xcode-select --install`; Debian/Ubuntu: `apt install clang`).

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt          # the versions we used
```

## Figures and tables of the paper (seconds)

```bash
python scripts/reproduce_paper.py
```

| Written | From |
|---|---|
| `short_paper/figures/{task,transport,differences,tries,limits}.png` (Figs. 1, 2, 5, 6, 7) | `short_paper/results/` |
| `short_paper/figures/families.tex` (Fig. 4) | the array positions |
| `short_paper/tables/{main,auc,tuning}.tex` (Tables II, III, IV) | `short_paper/results/raw/` |
| `short_paper/results/plotted/*.csv` | the values in each figure and table |

The figures use Times New Roman, or Liberation Serif where it is missing. The demo page is rebuilt with `python scripts/build_project_page.py`.

## Results, from the published simulation data (minutes)

```bash
python scripts/collect_results.py             # recomputes 150 mean losses from the single losses and compares
python -m pytest
python scripts/run_stage4.py --split test --open-test
python scripts/run_stage5.py --split test --open-test
python scripts/run_fresh.py judge
OMP_NUM_THREADS=1 python scripts/run_fgw.py   # choice by fused GW, added after the test, about 25 min
```

The last four overwrite files under `data/stage4`, `data/stage5` and `data/fresh`; run them on a copy to compare.

## Everything from the beginning

| Step | Script | Output |
|---|---|---|
| arrays: 2040 candidates, 400 kept, two halves | `generate_arrays.py` | `data/candidates.jsonl`, `data/arrays.jsonl` |
| optimization and transfer | `run_stage3.py` (about 14 core-hours) | `data/stage3/` |
| distances | `run_stage2.py` | `data/stage2/distances.npz` |
| exploration half | `run_stage4.py`, `run_stage4_extra.py`, `run_stage5.py`, `run_stage5_large.py` | `data/stage4/`, `data/stage5/` |
| test half, once | the same with `--split test --open-test` | |
| 200 further targets | `run_fresh.py make`, `modal_fresh.py`, `run_fresh.py judge` | `data/fresh/` |
| choice by fused GW (exploratory) | `run_fgw.py` | `data/fgw/` |
| measured data | `fetch_stage6.py` (475 MB), `run_stage6.py` | `data/stage6/` |

The test half has been opened, so `run_stage5.py` without `--split test` ends with the message that `frozen5.json` is left as it was. This is intended.

The 400 arrays were generated once, before any simulation, and not changed afterwards. `data/stage4/frozen_before_test.sha256` and `data/fresh/frozen_before_outcomes.sha256` hold the file hashes recorded before the test half and before the simulation of the further targets. Seeds: 2026 for the 400 arrays, 2027 for the further targets; each array stores its own.

The `modal_*.py` scripts run the simulations on the cloud service Modal. The simulation of the further targets uses it; its results are in `data/fresh/`. The others have local versions.

## Independent checks

`validation/` holds a second implementation of the main steps, written from the equations of the paper: the physics against Pulser's emulator and an integrator in SI units, and the distances, choices, costs, and intervals against the reported ones. `validation/README.md` lists each question, the result, and the limits.

```bash
pip install pulser-simulation==1.10.3         # only for physics.py; a separate environment is safest
python validation/physics.py && python validation/evaluation.py && python validation/gw_check.py && python validation/report.py
```

## Data

- `data/arrays.jsonl`: one array per line: positions (in blockade radii and in micrometres), family, parameters, seed, half (`split`: `calibration` is the exploration half of the paper), role.
- `data/stage3/{1,2,3}pi/opt_<array>.npz`: every optimization run: start, best pulse, score, score at each evaluation. `transfer_<target>.npz`: score of each source pulse, and runs that start from them.
- `data/fresh/runs/`: the same for the further targets.
- `short_paper/results/README.md` explains the results folder.

## Measured data and acknowledgment

The measurements used here are the work of Kangheun Kim, Minhyuk Kim, Juyoung Park, Andrew Byun, and Jaewook Ahn:

- Dataset: figshare, [doi:10.6084/m9.figshare.23828004.v1](https://doi.org/10.6084/m9.figshare.23828004.v1) (2023).
- Description: "Quantum computing dataset of maximum independent set problem on king lattice of over hundred Rydberg atoms", [Scientific Data 11, 111 (2024)](https://doi.org/10.1038/s41597-024-02926-9).

Licence: the article is published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figshare record of the dataset states no licence (checked in December 2026), so all rights to the data remain with its authors. The full data are not included: `fetch_stage6.py` downloads them from figshare. This repository holds values derived from them, and `data/stage6/demo_shots.json`, a sample of 60 shots (filled and excited sites, with our predictions) shown on the project page and written by `demo_stage6.py`.

We thank the authors for making their data public. This project is independent of them, and they have not reviewed or endorsed it.
