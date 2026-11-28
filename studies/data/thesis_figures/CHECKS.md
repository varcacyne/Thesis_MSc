# Correctness checks for the Chapter 6 figures (21 November 2026)

Three comparisons, all from the frozen data in `studies/data`:

1. the values drawn in the original figures (read from the vector PDFs);
2. the values printed in the thesis tables and text;
3. the values drawn in the redrawn figures.

Win rates are exact fractions (wins out of 300 per seed). Means and s.d. are
computed from those, never from rounded per-seed values.

## 1. Original figures against the frozen data

| Figure | Values compared | Result |
|---|---|---|
| 6.1 HRL curves | every vertex of 3 seed lines | Each drawn vertex is a point of the centred 9-evaluation mean of `ablation_entropy/main_ce005_seed*/eval_history.csv` (within 0.0005 pt). Every data point lies within 0.17 pt (0.0009 win rate) of the drawn line. |
| 6.1 flat curves | budgets | Seeds end at 5.18M, 4.24M, 6.74M steps, sum 16.16M (thesis: 16.2M). HRL ends at 6.72M, 3.70M, 6.60M, sum 17.02M (thesis: 17.0M). |
| 6.1 greedy line | 1 | 0.326, matches `baseline_greedy`. |
| 6.2 | 12 bars, 30 seed dots | identical (difference < 1e-5) |
| 6.3 | 18 segments | integer counts out of 900, listed below |
| 6.4 | 21 bars | identical (difference < 1e-5) |
| 6.5 | 8 bars, 24 seed dots | identical (difference < 1e-5) |
| 6.6 | 7 means, 7 error bars, 4 best-fixed points | means and ±1 s.d. within 0.0003 |
| 6.6 | best fixed goal at K = 6 | drawn 0.4750, exact 0.4756. Stale: the table already prints 0.476. |
| 6.6 | goal-effect label at α = 0.5 | printed 0.406, exact 0.40667 (truncated, see §2) |

Goal choices by age (Figure 6.3, 900 decisions per age):

| Age | MIL | SCI | CIV | ECO | WON | GLD |
|---|---|---|---|---|---|---|
| 1 | 315 | 285 | 300 | 0 | 0 | 0 |
| 2 | 289 | 35 | 276 | 0 | 290 | 10 |
| 3 | 34 | 413 | 229 | 0 | 10 | 214 |

These counts agree with the text:

- military falls to 3.78% in age 3, below the 4% stated;
- ECO is never chosen;
- age 1 is balanced;
- age 2 has the wonder rush (32.2%);
- age 3 is science and guilds (45.9% and 23.8%).

Independent cross-check: the same three managers on the robustness deals
(`robustness/baseline/hrl_seed*/arms/learned-manager_goal_log.csv`, a
different deal set) give shares within 1.5 percentage points of every cell
above, ECO 0, and a CIV share of 82.2% for seed 0. The text gives 83.8% on
the headline deals.

## 2. Printed thesis values against the frozen data

134 printed values behind the six figures were checked:

- Tables tab:headline, tab:arms (including every per-seed value),
  tab:composition, tab:robustness, tab:alpha and tab:kablation;
- the goal-effect values quoted in the text.

131 were the correct rounding. Three were truncated instead of rounded and
were corrected in the thesis:

| Where | Exact | Was | Now |
|---|---|---|---|
| tab:alpha, Results text, Discussion: goal effect at α = 0.5 | 0.40667 | 0.406 | 0.407 |
| tab:kablation and Results text: learned − best fixed at K = 2 | −0.02556 | −0.025 | −0.026 |
| tab:kablation and Results text: learned − best fixed at K = 18 | −0.04778 | −0.047 | −0.048 |

After the correction all 134 values are the correct rounding.

## 3. Redrawn figures against the frozen data

Read back from the new PDFs with the same method:

- 6.2: 12 bar lengths, identical;
- 6.3: 13 non-zero segments × 9, equal to the counts above;
- 6.4: 21 bars, identical;
- 6.5: 8 bars, identical;
- 6.1: every vertex of the three flat seed lines is a value of
  `flat_learning_curves.csv`.

The seed means in 6.1 are new. They average the three smoothed seed curves on
a 20,000-step grid, only over the range that all three seeds cover
(up to 4.24M for flat and 3.70M for HRL).
