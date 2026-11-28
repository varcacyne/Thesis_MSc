### HRL main arm after phase C (nine-arm eval) - 3 seeds × 300 games

**Per seed**

| Seed run | Win rate | Mean margin | Mean rank |
| --- | --: | --: | --: |
| `learned-manager_games.csv` | 0.507 | +0.71 | 1.71 |
| `learned-manager_games.csv` | 0.370 | -3.92 | 1.96 |
| `learned-manager_games.csv` | 0.567 | +1.49 | 1.60 |

**Across seeds** (each seed = one sample; ± is population std)

| Metric | Mean ± std [95% CI] | Per-seed values |
| --- | --- | --- |
| win rate | 0.481 ± 0.082 [0.370, 0.567] | 0.507, 0.370, 0.567 |
| score margin | -0.57 ± 2.39 [-3.92, 1.49] | 0.71, -3.92, 1.49 |
| mean rank | 1.759 ± 0.151 [1.603, 1.963] | 1.710, 1.963, 1.603 |
| mean score | 51.66 ± 2.87 [47.95, 54.96] | 52.07, 47.95, 54.96 |

**Paired comparison vs `flat PPO (converged, pooled 3 seeds)`** (same deals, difference cancels deal luck)

| Metric | Difference [95% CI] | p (Wilcoxon) |
| --- | --- | --- |
| win rate | -0.324 [-0.368, -0.281] | 4.02e-28 |
| score margin | -9.61 [-10.73, -8.51] | 1.31e-36 |
| mean rank | +0.528 [+0.460, +0.594] | 2.68e-31 |
| mean score | -5.46 [-6.33, -4.59] | 1.66e-24 |
