# Gate G-A - phase A falsification test

**Behavioural separation.** Mean pairwise JSD between goals: **0.1647 bits**.
Flat-baseline null: 0.0018 bits (ratio 89.53x, need > 3x) - **PASS**.

**Intrinsic controllability** (mean per-step dPhi_g, VP):

| Goal | directed at g | directed elsewhere | dominant |
| --- | --: | --: | :-: |
| MIL | +0.646 | +0.516 | yes |
| SCI | +0.640 | +0.515 | yes |
| CIV | +0.598 | +0.471 | yes |
| ECO | +0.892 | +0.195 | yes |
| WON | +0.605 | +0.362 | yes |
| GLD | +0.296 | +0.262 | yes |

**Per-goal win rate** (scripted fixed goal, 200 games each):

| Goal | Win rate |
| --- | --: |
| MIL | 0.375 |
| SCI | 0.380 |
| CIV | 0.430 |
| ECO | 0.000 |
| WON | 0.335 |
| GLD | 0.350 |

## Verdict: PASS

