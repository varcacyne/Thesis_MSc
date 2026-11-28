### HRL K=2 (9 manager decisions/game) - 3 seeds × 300 games

**Per seed**

| Seed run | Win rate | Mean margin | Mean rank |
| --- | --: | --: | --: |
| `learned-manager_games.csv` | 0.417 | -1.68 | 1.84 |
| `learned-manager_games.csv` | 0.557 | +1.59 | 1.60 |
| `learned-manager_games.csv` | 0.427 | -2.18 | 1.85 |

**Across seeds** (each seed = one sample; ± is population std)

| Metric | Mean ± std [95% CI] | Per-seed values |
| --- | --- | --- |
| win rate | 0.467 ± 0.064 [0.417, 0.557] | 0.417, 0.557, 0.427 |
| score margin | -0.76 ± 1.67 [-2.18, 1.59] | -1.68, 1.59, -2.18 |
| mean rank | 1.763 ± 0.113 [1.603, 1.850] | 1.837, 1.603, 1.850 |
| mean score | 50.39 ± 1.63 [48.93, 52.67] | 49.56, 52.67, 48.93 |

**Paired comparison vs `flat PPO (converged, pooled 3 seeds)`** (same deals, difference cancels deal luck)

| Metric | Difference [95% CI] | p (Wilcoxon) |
| --- | --- | --- |
| win rate | -0.339 [-0.379, -0.298] | 1.05e-31 |
| score margin | -9.80 [-10.84, -8.76] | 2.26e-39 |
| mean rank | +0.532 [+0.468, +0.594] | 3.84e-33 |
| mean score | -6.73 [-7.55, -5.91] | 9.54e-35 |
