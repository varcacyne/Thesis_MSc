# Gate G-A - phase A falsification test

**Behavioural separation.** Mean pairwise JSD between goals: **0.1962 bits**.
Flat-baseline null: 0.0018 bits (ratio 106.65x, need > 3x) - **PASS**.

**Intrinsic controllability** (mean per-step dPhi_g, VP):

| Goal | directed at g | directed elsewhere | dominant |
| --- | --: | --: | :-: |
| MIL | +0.707 | +0.533 | yes |
| SCI | +0.747 | +0.553 | yes |
| CIV | +0.534 | +0.442 | yes |
| ECO | +0.946 | +0.188 | yes |
| WON | +0.587 | +0.340 | yes |
| GLD | +0.325 | +0.263 | yes |

**Per-goal win rate** (scripted fixed goal, 200 games each):

| Goal | Win rate |
| --- | --: |
| MIL | 0.395 |
| SCI | 0.435 |
| CIV | 0.415 |
| ECO | 0.000 |
| WON | 0.315 |
| GLD | 0.370 |

## Verdict: PASS

