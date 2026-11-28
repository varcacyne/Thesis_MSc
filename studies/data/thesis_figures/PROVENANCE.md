# Chapter 6 figures: data sources

The six Chapter 6 figures of the thesis are drawn by

    python -m seven_wonders_eval.thesis_figures --out figures

Redrawn on 21 November 2026 for readability: thinner seed lines with a seed
mean, units on every axis, ±1 s.d. error bars instead of seed dots, legends
outside the data. The values are unchanged (see `CHECKS.md`).
Win rates in Figures 6.1, 6.2, 6.5 and 6.6 are plotted in percent (the stored
fractions × 100), and the goal effect in 6.6 in percentage points.

| Figure | File | Source |
|---|---|---|
| 6.1 | `fig_learning_curves.pdf` | Centred rolling mean over 9 evaluations (truncated at the ends) of HRL `ablation_entropy/main_ce005_seed{0,1,2}/eval_history.csv` and flat `flat_conv/flat_conv_seed{0,1,2}/eval_history.csv`. Greedy line: `baseline_greedy/games.csv`. |
| 6.2 | `fig_final_winrate.pdf` | Flat: `_pooled_flat_games.csv` (rows 0–299, 300–599, 600–899 are seeds 0, 1, 2). HRL arms: `main_arm/postC_eval_seed{0,1,2}/arms/*_games.csv`. Baselines: `baseline_greedy/games.csv`, `baseline_random/games.csv`. |
| 6.3 | `fig_goal_usage.pdf` | `main_arm/postC_eval_seed{0,1,2}/arms/learned-manager_goal_log.csv`, pooled. |
| 6.4 | `fig_score_composition.pdf` | `_pooled_flat_games.csv`, `main_arm/postC_eval_seed*/arms/learned-manager_games.csv` (pooled), `baseline_greedy/games.csv`. |
| 6.5 | `fig_robustness.pdf` | `robustness/{baseline,seat2,players4,night}/flat_seed*/games.csv` and `.../hrl_seed*/arms/learned-manager_games.csv`. |
| 6.6 | `fig_ablations.pdf` | (a) `ablation_alpha/alpha{0,1}_seed*_eval`, `main_arm/postC_eval_seed*` for α = 0.5. (b) `ablation_k/k{18,3,2}_seed*_eval`, `main_arm/postC_eval_seed*` for K = 6. "Best fixed goal" is the best of the six fixed-goal arms within each seed, averaged over seeds. "Goal effect" is the max−min spread of the six fixed-goal arms within each seed, averaged over seeds. |

Spread over seeds is the population standard deviation (ddof = 0) everywhere.

## Series recovered from the original PDFs (superseded)

Two inputs were never frozen as raw logs. They stayed on the Komondor cluster
under `runs/`:

- the flat runs' `eval_history.csv`, which Figure 6.1 plots;
- the headline `learned-manager_goal_log.csv`, which Figure 6.3 plots.

`extract_from_pdf.py` reads them back from the vector figures committed in
`1c05395`:

- `fig_learning_curves.pdf`, blob `e14b2f5b8e1662beb4067d3ee0977005e180b1f0`;
- `fig_goal_usage.pdf`, blob `3dd928a4b4fb12c18521f200c413291b735daa9b`.

Axis positions are calibrated on the drawn gridlines.

- `flat_learning_curves.csv`: the smoothed win rate at every vertex that
  matplotlib kept when it saved the line. Nearly collinear vertices were
  dropped at save time, so seeds 0, 1 and 2 have 240, 203 and 307 of the
  evaluation points. Steps snap to the 20,000-step evaluation grid within
  100 steps. Win rates are accurate to about 1e-5.
- `goal_usage_by_age.csv`: exact decision counts. Every segment height × 9 is
  an integer to within 1e-3, and every age sums to 900 decisions
  (3 seeds × 300 games × 1 decision per age).

The raw files were frozen on the cluster in commit `6cfa55d` and pulled on
2026-11-22. Since then the figures read the raw files, and the two recovered
CSVs above are kept only as the record of this cross-check. The commit
contains:

- `flat_conv/flat_conv_seed*/eval_history.csv` and `run_config.json`
  (50 games per evaluation, every 20,000 steps);
- `main_arm/postC_eval_seed*/arms/learned-manager_goal_log.csv`.

The cluster report (`../cluster_report_2026-11-22.md`) confirms that
both recovered series match the raw files exactly:

- the centred 9-evaluation mean at 20k, 1M, 2M, 3M, 4M steps and the last step
  of each flat seed: 18 of 18 values equal to 4 decimals;
- the row counts 259, 212 and 337 equal last step / 20,000;
- the pooled goal counts: 18 of 18 cells equal;
- the CIV share of seed 0: 83.8%.

Full comparison after the pull:

- all 750 recovered flat vertices equal the smoothed raw curves within 4e-6;
- the 61 evaluations that matplotlib had dropped lie within 0.0011 of the
  drawn line;
- the pooled goal counts match the raw logs in 18 of 18 cells.

Redrawn from the raw files, `fig_goal_usage.pdf` is byte-identical. In
`fig_learning_curves.pdf`, every drawn vertex equals a raw smoothed value.
