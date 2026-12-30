# All results behind the paper

| Folder or file | Content |
|---|---|
| `raw/` | exact copies of the result files, as the runs wrote them |
| `per_target/pairs_test.csv` | test half: 100 targets x 100 sources, four distances and the loss at pi, 2 pi, 3 pi |
| `per_target/pairs_further.csv` | the same for the 200 further targets x 200 sources (both libraries) |
| `per_target/chosen.csv` | the ten sources each method picks for each target, and their losses |
| `per_target/pulses.csv` | best pulse of each array, its score, and the number of runs behind it |
| `per_target/optimisation_summary.json` | counts of runs and evaluations quoted in the text |
| `plotted/` | the values in every figure and table, one CSV each |
| `crosscheck.csv` | mean loss and targets served, recomputed from the single losses, beside the value in the raw file |
| `MANIFEST.csv` | every copy, its original under `data/`, and the SHA-256 |

| In the paper | Plotted values | Raw file |
|---|---|---|
| Fig. 1 | `plotted/fig1_task.csv` | `per_target/pairs_test.csv`, `per_target/pulses.csv` |
| Fig. 2 | `plotted/fig2_transport.csv` | computed from positions; D0 compared with `per_target/pairs_test.csv` |
| Fig. 5, Table II | `plotted/fig5_differences.csv`, `table1_main.csv` | `raw/3_choice/results_test.json`, `raw/4_further_targets/results.json`; FGW: `raw/3_choice_fgw/results.json` (after the test) |
| Fig. 6 | `plotted/fig6_tries.csv` | (a) `raw/4_further_targets/results.json`, (b) `raw/3_choice/large_calibration.json`; FGW: `raw/3_choice_fgw/results.json` |
| Fig. 7 | `plotted/fig7_limits.csv` | (a) `raw/3_choice/results_test.json`, (b) `raw/5_measured_data/results_locked.json`, `reach_check.json` |
| Table III | `plotted/table2_auc.csv` | `raw/2_ranking/results_test.json` |
| Table IV | `plotted/table3_tuning.csv` | `raw/3_choice/results_test.json` |

Losses are fractions in `raw/` and `per_target/`, percent in `plotted/`. "calibration" is the exploration half of the paper, "fixed" with one pulse is the generic pulse.

The folder is written by `scripts/collect_results.py` and `scripts/plot_short_paper.py`. Do not edit it by hand.
