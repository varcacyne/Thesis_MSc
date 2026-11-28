### HRL manager entropy c_e=0.05, main arm (phase B) - 3 seeds × 300 games

**Per seed**

| Seed run | Win rate | Mean margin | Mean rank |
| --- | --: | --: | --: |
| `learned-manager_games.csv` | 0.397 | -3.42 | 1.90 |
| `learned-manager_games.csv` | 0.370 | -3.92 | 1.96 |
| `learned-manager_games.csv` | 0.440 | -1.32 | 1.83 |

**Across seeds** (each seed = one sample; ± is population std)

| Metric | Mean ± std [95% CI] | Per-seed values |
| --- | --- | --- |
| win rate | 0.402 ± 0.029 [0.370, 0.440] | 0.397, 0.370, 0.440 |
| score margin | -2.89 ± 1.12 [-3.92, -1.32] | -3.42, -3.92, -1.32 |
| mean rank | 1.899 ± 0.055 [1.830, 1.963] | 1.903, 1.963, 1.830 |
| mean score | 48.74 ± 1.00 [47.95, 50.14] | 48.11, 47.95, 50.14 |

**Paired comparison vs `flat PPO (converged, pooled 3 seeds)`** (same deals, difference cancels deal luck)

| Metric | Difference [95% CI] | p (Wilcoxon) |
| --- | --- | --- |
| win rate | -0.403 [-0.443, -0.362] | 2.65e-36 |
| score margin | -11.93 [-12.98, -10.87] | 2.09e-45 |
| mean rank | +0.668 [+0.604, +0.731] | 4.05e-40 |
| mean score | -8.38 [-9.20, -7.56] | 3.88e-41 |
