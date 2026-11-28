### flat PPO (shaped, run to convergence) - 3 seeds × 300 games

**Per seed**

| Seed run | Win rate | Mean margin | Mean rank |
| --- | --: | --: | --: |
| `final_eval_games.csv` | 0.810 | +8.69 | 1.23 |
| `final_eval_games.csv` | 0.817 | +9.21 | 1.23 |
| `final_eval_games.csv` | 0.790 | +9.23 | 1.23 |

**Across seeds** (each seed = one sample; ± is population std)

| Metric | Mean ± std [95% CI] | Per-seed values |
| --- | --- | --- |
| win rate | 0.806 ± 0.011 [0.790, 0.817] | 0.810, 0.817, 0.790 |
| score margin | 9.04 ± 0.25 [8.69, 9.23] | 8.69, 9.21, 9.23 |
| mean rank | 1.231 ± 0.002 [1.230, 1.233] | 1.230, 1.230, 1.233 |
| mean score | 57.12 ± 0.29 [56.71, 57.40] | 56.71, 57.24, 57.40 |

**Paired comparison vs `greedy`** (same deals, difference cancels deal luck)

| Metric | Difference [95% CI] | p (Wilcoxon) |
| --- | --- | --- |
| win rate | +0.459 [+0.398, +0.520] | 6.47e-28 |
| score margin | +13.70 [+12.26, +15.15] | 4.38e-39 |
| mean rank | -0.772 [-0.872, -0.671] | 1.08e-31 |
| mean score | +8.23 [+7.20, +9.27] | 1.65e-32 |
