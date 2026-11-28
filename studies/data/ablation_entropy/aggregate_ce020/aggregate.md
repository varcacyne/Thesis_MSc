### HRL manager entropy c_e=0.20 (phase B) - 3 seeds × 300 games

**Per seed**

| Seed run | Win rate | Mean margin | Mean rank |
| --- | --: | --: | --: |
| `learned-manager_games.csv` | 0.393 | -4.35 | 1.94 |
| `learned-manager_games.csv` | 0.397 | -3.23 | 1.91 |
| `learned-manager_games.csv` | 0.467 | -1.03 | 1.76 |

**Across seeds** (each seed = one sample; ± is population std)

| Metric | Mean ± std [95% CI] | Per-seed values |
| --- | --- | --- |
| win rate | 0.419 ± 0.034 [0.393, 0.467] | 0.393, 0.397, 0.467 |
| score margin | -2.87 ± 1.38 [-4.35, -1.03] | -4.35, -3.23, -1.03 |
| mean rank | 1.868 ± 0.080 [1.757, 1.940] | 1.940, 1.907, 1.757 |
| mean score | 48.79 ± 1.39 [47.25, 50.62] | 47.25, 48.51, 50.62 |

**Paired comparison vs `flat PPO (converged, pooled 3 seeds)`** (same deals, difference cancels deal luck)

| Metric | Difference [95% CI] | p (Wilcoxon) |
| --- | --- | --- |
| win rate | -0.387 [-0.429, -0.343] | 2.98e-33 |
| score margin | -11.91 [-12.96, -10.86] | 4.89e-45 |
| mean rank | +0.637 [+0.571, +0.702] | 6.94e-37 |
| mean score | -8.33 [-9.12, -7.53] | 1.31e-42 |
