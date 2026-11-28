> Archived design-phase note. It is kept as the record behind numbers that the thesis reports. Mentions of HRL.md, PLAN.md, the rulebook PDF and tests/ refer to files removed in the repository clean-up of 25 November 2026.

# Study: Reward Function for the Flat Baseline and the HRL Worker

*Date: 2026-07-15 · Task T2.3 of [PLAN.md](../PLAN.md). Implementations live in
`seven_wonders_rl/pipeline.py` (`win_loss_reward`, `score_margin_reward`,
`ShapedMarginReward`, factory `make_reward`); contracts pinned by
`tests/test_rewards.py`.*

## In a nutshell (conclusions)

- **Primary training reward: `ShapedMarginReward` (potential-based shaping on
  the score margin, γ_shaping = 1).** It emits a signal on ~85% of agent
  decisions (measured below) instead of only at the final one, while - by the
  Ng–Harada–Russell potential-shaping theorem - leaving the optimal policy of
  the score-margin objective unchanged.
- **Headline evaluation metric stays win rate**, measured by the
  `seven_wonders_eval` harness independently of whatever reward was used in
  training. Training reward and evaluation metric are deliberately decoupled.
- `win_loss_reward` (the true objective) and `score_margin_reward` (terminal
  margin) are kept as ablation arms for the T2.2 baseline runs; the choice
  here is a *default*, and the empirical comparison rides along with the PPO
  baseline training (3 seeds per arm), because a short-budget comparison
  would be noise.
- Nothing here is HRL-specific yet: the worker's *intrinsic* goal-conditioned
  rewards (T3.2) will be added on top of this terminal/shaped backbone.

## 1. The problem

One episode is exactly 18 agent decisions (3 ages × 6 turns). A purely
terminal reward gives one scalar per episode; every mid-game advantage
estimate then leans on the learned value function alone. Additionally,
win/loss collapses very different outcomes (−1 for both a 1-point loss and a
40-point collapse), which empirically slows early learning when the agent is
far below opponent strength - exactly our regime, where random play loses ~30
points on average (see [baseline_results.md](baseline_results.md)).

## 2. Candidates

| Reward | Signal | Aligned with objective? | Risk |
| --- | --- | --- | --- |
| `win_loss` | terminal ±1/0 | exactly the game objective | weakest learning signal; no gradient between blowout and near-miss |
| `score_margin` | terminal, integer VP margin | proxy: max E[margin] ≠ max P[win] in principle | negligible in practice: margin and win are monotonically linked through one scalar; encourages point-maximising play even in decided games |
| `ShapedMarginReward` | dense, per-turn Δ of current margin | same optimal policy as `score_margin` (see §3) | potential is lumpy (see §4); tiny bias if training γ < 1 |

## 3. Why potential-based shaping is safe

Let Φ(s) = (agent's current total score) − (best opponent's current total),
computed from the engine's `score_breakdown`, which is well-defined mid-game.
The shaped reward is `r_t = γ·Φ(s_{t+1}) − Φ(s_t)`. Ng, Harada & Russell
(1999) prove any such reward transformation preserves the set of optimal
policies. With γ_shaping = 1 the episode return telescopes:

```text
Σ_t r_t = Φ(s_T) − Φ(s_0) = final margin − 0
```

(the start is symmetric: every player has 3 coins → margin 0; asserted in
`test_shaped_reward_telescopes_to_terminal_margin`). So the *return* seen by
PPO equals the terminal-margin return exactly - only its distribution over
time steps changes, which is precisely what improves temporal credit
assignment.

**γ caveat:** exact invariance requires the shaping γ to equal the training
discount. Episodes are 18 steps, so we train with `gamma = 1.0` when using the
shaped reward (an 18-step undiscounted horizon is unproblematic for PPO) -
alternatively `ShapedMarginReward(gamma=0.995)` matches a discounted setup.

## 4. Measured signal density (50 random-policy games, seed 0)

| Quantity | Value |
| --- | --- |
| Steps with nonzero reward | **762 / 900 (85%)** vs 5.6% (1/18) for terminal rewards |
| Mean \|r\| per step | 2.76 VP |
| Nonzero-rate by turn | 0.70–0.98, rising toward age ends |

Known lumpiness of Φ (acceptable, documented): military tokens only materialise
at age ends (shields accumulate invisibly to Φ between conflicts); science is
quadratic, so completing sets late produces jumps; copied-guild value appears
only once the Olympia-B stage is built. Φ is still a function of the Markov
state, so none of this breaks the invariance argument.

## 5. Decision

1. **Default/`primary`: `shaped`** (`make_reward("shaped")`) for flat PPO
   baseline training and later for the HRL worker's extrinsic component.
2. Report **win rate** (with bootstrap CIs) from the harness as the thesis
   headline metric for every agent, whatever it was trained on.
3. Keep `margin` and `win` as reward-ablation arms in T2.2 (one extra seed
   set each, cut first if compute is tight, as per PLAN.md risk table).

## 6. Follow-ups

- T3.2 will add per-goal intrinsic rewards (military/science/… sub-score
  deltas) mixed as `r = α·intrinsic + shaped/terminal`; the sub-score fields
  needed already exist in `ScoreBreakdown`.
- If PPO with `win` proves surprisingly competitive in T2.2, prefer it in the
  final comparison for cleanliness of the objective; the thesis narrative
  should report the reward study either way.
