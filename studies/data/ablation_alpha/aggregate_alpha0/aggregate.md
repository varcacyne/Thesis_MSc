### HRL alpha=0 (conditioning without incentive) - 3 seeds × 300 games

**Per seed**

| Seed run | Win rate | Mean margin | Mean rank |
| --- | --: | --: | --: |
| `learned-manager_games.csv` | 0.850 | +10.54 | 1.17 |
| `learned-manager_games.csv` | 0.887 | +10.50 | 1.13 |
| `learned-manager_games.csv` | 0.860 | +10.26 | 1.17 |

**Across seeds** (each seed = one sample; ± is population std)

| Metric | Mean ± std [95% CI] | Per-seed values |
| --- | --- | --- |
| win rate | 0.866 ± 0.015 [0.850, 0.887] | 0.850, 0.887, 0.860 |
| score margin | 10.43 ± 0.12 [10.26, 10.54] | 10.54, 10.50, 10.26 |
| mean rank | 1.159 ± 0.018 [1.133, 1.173] | 1.170, 1.133, 1.173 |
| mean score | 58.17 ± 0.17 [57.93, 58.33] | 57.93, 58.25, 58.33 |

**Paired comparison vs `flat PPO (converged, pooled 3 seeds)`** (same deals, difference cancels deal luck)

| Metric | Difference [95% CI] | p (Wilcoxon) |
| --- | --- | --- |
| win rate | +0.060 [+0.030, +0.091] | 4.07e-05 |
| score margin | +1.39 [+0.64, +2.13] | 6.81e-04 |
| mean rank | -0.072 [-0.110, -0.036] | 1.06e-03 |
| mean score | +1.05 [+0.53, +1.56] | 2.30e-04 |
