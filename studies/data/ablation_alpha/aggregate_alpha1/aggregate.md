### HRL alpha=1 (pure order-following) - 3 seeds × 300 games

**Per seed**

| Seed run | Win rate | Mean margin | Mean rank |
| --- | --: | --: | --: |
| `learned-manager_games.csv` | 0.267 | -6.83 | 2.18 |
| `learned-manager_games.csv` | 0.213 | -8.15 | 2.26 |
| `learned-manager_games.csv` | 0.250 | -6.58 | 2.20 |

**Across seeds** (each seed = one sample; ± is population std)

| Metric | Mean ± std [95% CI] | Per-seed values |
| --- | --- | --- |
| win rate | 0.243 ± 0.022 [0.213, 0.267] | 0.267, 0.213, 0.250 |
| score margin | -7.19 ± 0.69 [-8.15, -6.58] | -6.83, -8.15, -6.58 |
| mean rank | 2.212 ± 0.037 [2.177, 2.263] | 2.177, 2.263, 2.197 |
| mean score | 46.70 ± 1.15 [45.43, 48.22] | 46.45, 45.43, 48.22 |

**Paired comparison vs `flat PPO (converged, pooled 3 seeds)`** (same deals, difference cancels deal luck)

| Metric | Difference [95% CI] | p (Wilcoxon) |
| --- | --- | --- |
| win rate | -0.562 [-0.601, -0.522] | 4.33e-44 |
| score margin | -16.23 [-17.33, -15.12] | 7.81e-50 |
| mean rank | +0.981 [+0.916, +1.046] | 1.32e-46 |
| mean score | -10.42 [-11.34, -9.49] | 8.82e-45 |
