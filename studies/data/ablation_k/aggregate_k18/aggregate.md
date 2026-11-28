### HRL K=18 (1 manager decision/game) - 3 seeds × 300 games

**Per seed**

| Seed run | Win rate | Mean margin | Mean rank |
| --- | --: | --: | --: |
| `learned-manager_games.csv` | 0.507 | +0.72 | 1.68 |
| `learned-manager_games.csv` | 0.537 | +1.18 | 1.64 |
| `learned-manager_games.csv` | 0.527 | +0.76 | 1.66 |

**Across seeds** (each seed = one sample; ± is population std)

| Metric | Mean ± std [95% CI] | Per-seed values |
| --- | --- | --- |
| win rate | 0.523 ± 0.012 [0.507, 0.537] | 0.507, 0.537, 0.527 |
| score margin | 0.89 ± 0.21 [0.72, 1.18] | 0.72, 1.18, 0.76 |
| mean rank | 1.657 ± 0.016 [1.637, 1.677] | 1.677, 1.637, 1.657 |
| mean score | 51.84 ± 0.52 [51.37, 52.57] | 51.59, 51.37, 52.57 |

**Paired comparison vs `flat PPO (converged, pooled 3 seeds)`** (same deals, difference cancels deal luck)

| Metric | Difference [95% CI] | p (Wilcoxon) |
| --- | --- | --- |
| win rate | -0.282 [-0.326, -0.238] | 3.40e-24 |
| score margin | -8.15 [-9.18, -7.12] | 1.15e-33 |
| mean rank | +0.426 [+0.361, +0.490] | 5.32e-27 |
| mean score | -5.28 [-6.09, -4.48] | 2.25e-26 |
