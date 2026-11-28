# Checks of the table-composition data (2026-11-22)

These checks back Section 6.9 ("Table size and agent mix", `sec:results:composition`)
and Table `tab:tablemix`. The aggregate CSVs in this folder are the primary record. Per-game records
were never written: `komondor/composition_eval.py` keeps the seat records in
memory and writes only `composition_<n>p.csv`, according to the cluster
cluster report of 2026-11-22. The drivers are tracked since commit `6cfa55d` (`komondor/composition_eval.py`, `komondor/multiagent_eval.py`). The
checks below therefore test the aggregates:

## 1. Internal consistency: 594 checks, 0 failures

All 76 rows of `composition_{3..7}p.csv` (53 compositions, 16 without rule bots)
were checked for the following:

- flat + HRL + bots = players;
- `seats` equals the number of agents of that arm, and `games` = 240 × seats;
- `chance` = 1/players;
- `win_rate × games` is a whole number of wins, within the 4-dp rounding;
- `mean_rank` is at least 2 − win rate and at most `players`;
- the wins of all learned seats in one composition are at most 240.

The rank sums lie inside the bounds possible for k learned seats.

Tables without rule bots have exactly one winner per game
(`seven_wonders_eval/multiagent.py`: `won = ranking[0] is seat`). Each of the
16 such compositions has wins summing to exactly 240, and ranks summing to
240 · n(n+1)/2 within rounding.

## 2. Agreement with independent evaluations of the same agents

| Comparison | Result |
|---|---|
| Single agent + bots (seed-0 agent) vs `scaling.csv` (base seed 3,000,000, 3 seeds × 200 games, seat 0), 10 rows | \|z\| > 1.96 in 1 of 10 (6p HRL: 0.117 vs 0.177, z = −2.15). Chance expectation is about 0.5 of 10. |
| 3p and 4p single agent vs robustness slice (base seed 2,000,000, 900 games) | z between −1.04 and +0.45 |
| One flat + one HRL + bots vs `head2head.csv` (3p and 7p, 3 seeds × 200 games, seats swapped halfway) | z between −1.72 and +1.53 |

## 3. Values used in the thesis (exact wins out of 240)

| Players | Flat alone | HRL alone | Same table: flat | Same table: HRL | Flat − HRL, same table |
|---|---|---|---|---|---|
| 3 | 203 (0.846) | 120 (0.500) | 151 (0.629) | 56 (0.233) | 0.396 |
| 4 | 133 (0.554) | 63 (0.263) | 81 (0.338) | 40 (0.167) | 0.171 |
| 5 | 113 (0.471) | 54 (0.225) | 69 (0.288) | 24 (0.100) | 0.188 |
| 6 | 90 (0.375) | 28 (0.117) | 59 (0.246) | 20 (0.083) | 0.163 |
| 7 | 67 (0.279) | 31 (0.129) | 39 (0.163) | 18 (0.075) | 0.088 |

Rounding is half-up. 63/240, 81/240, 69/240 and 39/240 are exact ties at the
fourth decimal.

The HRL agent alone, compared with 1/n (binomial s.e. over 240 games):

| Players | Distance from 1/n |
|---|---|
| 3 | +5.48 s.e. |
| 4 | +0.45 s.e. |
| 5 | +0.97 s.e. |
| 6 | −2.08 s.e. |
| 7 | −0.61 s.e. |

Mixed compositions (both arms at the table): 23.

- The flat agent has the higher per-seat win rate in 19 of them.
- In the other four, it is lower by at most 0.0208:
  - 4p with 2 flat, 1 HRL, 1 bot;
  - 7p with 2 flat, 1 HRL, 4 bots;
  - 7p with 2 flat, 2 HRL, 3 bots;
  - 7p with 3 flat, 3 HRL, 1 bot.

Two agents of the same arm, share of games won by the pair:

| Players | Two flat | One flat alone | Two HRL | One HRL alone |
|---|---|---|---|---|
| 3 | 0.817 | 0.846 | 0.588 | 0.500 |
| 4 | 0.479 | 0.554 | 0.392 | 0.263 |
| 5 | 0.404 | 0.471 | 0.300 | 0.225 |
| 6 | 0.346 | 0.375 | 0.171 | 0.117 |
| 7 | 0.221 | 0.279 | 0.150 | 0.129 |

## 4. Seat and seed assignment (cluster cluster report 2026-11-22, C3)

- **Which agents:** agent j of an arm is the one trained with seed (j mod 3).
  Flat agents come first in the list. So the single-agent and one-of-each rows
  (Table tab:tablemix) use the seed-0 agents only.
- **Blocks:** each composition has min(n, 4) rotations of 240 / rotations games
  (80 at 3 players, 60 otherwise).
- **Seats:** in rotation r, agent j sits in seat (j + r) mod n.
- **Deals:** each rotation has its own deal set, base seed 4,000,000 + r·100,000.

So at 5–7 players each agent visits 4 of the n seats.

The robustness cross-check in §2 compares these seed-0 agents with the 3-seed
robustness means, so it is a plausibility check only.
