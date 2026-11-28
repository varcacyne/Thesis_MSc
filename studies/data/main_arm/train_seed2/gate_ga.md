# Gate G-A - phase A falsification test

**Behavioural separation.** Mean pairwise JSD between goals: **0.1637 bits**.
Flat-baseline null: 0.0018 bits (ratio 88.96x, need > 3x) - **PASS**.

**Intrinsic controllability** (mean per-step dPhi_g, VP):

| Goal | directed at g | directed elsewhere | dominant |
| --- | --: | --: | :-: |
| MIL | +0.757 | +0.531 | yes |
| SCI | +1.299 | +0.422 | yes |
| CIV | +0.632 | +0.432 | yes |
| ECO | +0.868 | +0.195 | yes |
| WON | +0.578 | +0.306 | yes |
| GLD | +0.396 | +0.257 | yes |

**Per-goal win rate** (scripted fixed goal, 200 games each):

| Goal | Win rate |
| --- | --: |
| MIL | 0.325 |
| SCI | 0.305 |
| CIV | 0.350 |
| ECO | 0.020 |
| WON | 0.295 |
| GLD | 0.390 |

## Verdict: PASS

