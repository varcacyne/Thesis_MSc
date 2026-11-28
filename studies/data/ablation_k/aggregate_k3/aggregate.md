### HRL K=3 (6 manager decisions/game) - 3 seeds × 300 games

**Per seed**

| Seed run | Win rate | Mean margin | Mean rank |
| --- | --: | --: | --: |
| `learned-manager_games.csv` | 0.537 | +1.86 | 1.63 |
| `learned-manager_games.csv` | 0.447 | -2.30 | 1.83 |
| `learned-manager_games.csv` | 0.530 | +1.02 | 1.68 |

**Across seeds** (each seed = one sample; ± is population std)

| Metric | Mean ± std [95% CI] | Per-seed values |
| --- | --- | --- |
| win rate | 0.504 ± 0.041 [0.447, 0.537] | 0.537, 0.447, 0.530 |
| score margin | 0.19 ± 1.80 [-2.30, 1.86] | 1.86, -2.30, 1.02 |
| mean rank | 1.714 ± 0.086 [1.633, 1.833] | 1.633, 1.833, 1.677 |
| mean score | 52.12 ± 2.30 [48.87, 53.94] | 53.55, 48.87, 53.94 |

**Paired comparison vs `flat PPO (converged, pooled 3 seeds)`** (same deals, difference cancels deal luck)

| Metric | Difference [95% CI] | p (Wilcoxon) |
| --- | --- | --- |
| win rate | -0.301 [-0.344, -0.258] | 5.77e-27 |
| score margin | -8.85 [-9.94, -7.76] | 1.69e-34 |
| mean rank | +0.483 [+0.419, +0.547] | 4.48e-31 |
| mean score | -5.00 [-5.85, -4.15] | 1.42e-22 |
