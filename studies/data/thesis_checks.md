# Thesis number checks (copy-edit second pass, 2 November 2026)

Recomputed from the frozen data in this directory and from the per-seed values printed in the thesis. Regenerate the data-derived tables by rerunning the snippet at the end. Spread over seeds: population s.d. (`numpy.std`, ddof = 0), as in `seven_wonders_eval/compare.py::aggregate_seeds`; sample s.d. (ddof = 1) shown for comparison.

## 1. Robustness slice (Table tab:robustness), base seed 2,000,000, 300 games per seed

| condition | arm | seed 0 | seed 1 | seed 2 | mean | pop. s.d. (thesis) | sample s.d. (old thesis value) |
| --- | --- | --: | --: | --: | --: | --: | --: |
| baseline | flat | 0.860 | 0.857 | 0.830 | 0.849 | 0.013 | 0.016 |
| baseline | HRL | 0.543 | 0.430 | 0.640 | 0.538 | 0.086 | 0.105 |
| seat2 | flat | 0.827 | 0.833 | 0.867 | 0.842 | 0.017 | 0.021 |
| seat2 | HRL | 0.580 | 0.427 | 0.617 | 0.541 | 0.082 | 0.101 |
| players4 | flat | 0.527 | 0.540 | 0.547 | 0.538 | 0.008 | 0.010 |
| players4 | HRL | 0.277 | 0.170 | 0.320 | 0.256 | 0.063 | 0.077 |
| night | flat | 0.857 | 0.843 | 0.817 | 0.839 | 0.017 | 0.020 |
| night | HRL | 0.467 | 0.383 | 0.563 | 0.471 | 0.074 | 0.090 |

## 2. Nine-arm evaluation (Table tab:arms), per-seed values as printed in the thesis

Source per-seed values: `runs/hrl_postC_seed*/arms_summary.md` on the cluster (not in this repository).

| arm | seed 0 | seed 1 | seed 2 | mean | pop. s.d. (thesis) | sample s.d. (old thesis value) |
| --- | --: | --: | --: | --: | --: | --: |
| learned manager | 0.507 | 0.370 | 0.567 | 0.481 | 0.082 | 0.101 |
| fixed SCI | 0.523 | 0.420 | 0.483 | 0.475 | 0.042 | 0.052 |
| fixed CIV | 0.507 | 0.417 | 0.410 | 0.445 | 0.044 | 0.054 |
| fixed MIL | 0.477 | 0.397 | 0.370 | 0.415 | 0.045 | 0.056 |
| fixed GLD | 0.467 | 0.347 | 0.393 | 0.402 | 0.049 | 0.061 |
| fixed WON | 0.320 | 0.293 | 0.430 | 0.348 | 0.059 | 0.073 |
| uniform | 0.333 | 0.243 | 0.423 | 0.333 | 0.073 | 0.090 |
| age schedule | 0.110 | 0.050 | 0.350 | 0.170 | 0.130 | 0.159 |
| fixed ECO | 0.020 | 0.000 | 0.187 | 0.069 | 0.084 | 0.103 |

Goal effect, main arm: spread of fixed-goal means = 0.406; mean of per-seed spreads = 0.406 (per seed 0.503, 0.420, 0.296).

## 3. Flat headline (Tables tab:flat, tab:composition), `_pooled_flat_games.csv`, 3 × 300 games, base seed 1,000,000

| quantity | value |
| --- | --: |
| won | 0.806 |
| margin | 9.042 |
| rank | 1.231 |
| agent_total | 57.120 |
| score_military | 13.579 |
| score_treasury | 5.584 |
| score_wonders | 8.816 |
| score_civilian | 14.657 |
| score_commercial | 2.983 |
| score_guilds | 9.714 |
| score_science | 1.787 |
| seed 0: win / margin / science | 0.810 / 8.69 / 1.62 |
| seed 1: win / margin / science | 0.817 / 9.21 / 1.83 |
| seed 2: win / margin / science | 0.790 / 9.23 / 1.90 |

## 4. Step budgets (Table tab:budget)

| seed | flat | HRL total | HRL − flat |
| --- | --: | --: | --: |
| 0 | 5,180,000 | 6,720,000 | +1,540,000 |
| 1 | 4,240,000 | 3,700,032 | -539,968 |
| 2 | 6,740,000 | 6,600,000 | -140,000 |
| total | 16,160,000 | 17,020,032 | +860,032 |

HRL used more steps than flat on seed 0 only, and more in total.

## 5. Other derived values

- Phase increments (Table tab:phases): A→B +0.142 win rate (+8.61 margin); B→C +0.079 (+2.32).
- Binomial s.e. of a win rate near 0.48 over 300 games: 0.0288.
- K ablation: 18/K = 9, 6, 3, 1; span of learned-manager means 0.524 − 0.467 = 0.057; learned − best fixed: −0.025, +0.011 (printed +0.010), +0.006, −0.047.
- 6.07M parameters: separate policy and value MLPs 5667→512→256 (+21 logits / +1 value).

## 6. Facts read from the code (used in the thesis text)

| fact | file |
| --- | --- |
| training wonder sides: each board day or night with p = 1/2 (`wonder_mode="random"`) | `seven_wonders_engine/engine.py `_build_players`` |
| phase A goals: per episode, p = 1/2 one uniform goal for the episode, else a fresh uniform goal per segment | `seven_wonders_hrl/schedules.py `Mixed`` |
| worker reward normalisation: extrinsic 2.617; MIL 0.905, SCI 0.296, CIV 0.685, ECO 0.630, WON 0.630, GLD 0.419 | `seven_wonders_hrl/goals.py `GOAL_SCALES`, `WorkerReward`` |
| stability guard: win-rate drop > 0.05 twice, 60 games, then reload `*_preC` | `train_hrl.py phase C` |
| phase C learning rate 9e-5 (= 0.3 × 3e-4) | `train_hrl.py `lr_for(args, 9e-5, 9e-6)`` |
| Gate G-A action classes: 7 card colours + wonder + discard; controllability = on-goal ΔΦ_g > mean off-goal ΔΦ_g | `seven_wonders_hrl/gate.py` |
| greedy bot: one-step weighted move score, highest wins | `seven_wonders_engine/cli.py `move_value`, `effect_value`` |
| separate policy and value networks (`net_arch` pi/vf) | `train_ppo.py, train_hrl.py` |
| HRL periodic-evaluation defaults 50,000 steps / 40 games (flat: 20,000 / 50) | `train_hrl.py, train_ppo.py argparse` |

## 7. Cluster numbers (resolved 2026-11-03)

All numbers previously listed here as unsourced now have per-seed sources in
`studies/data/{ablation_alpha,ablation_k,ablation_entropy,main_arm}/` (commit `aaa9485`,
pulled 2026-11-03). Every value below was recomputed from the raw `*_games.csv` and
`eval_history.csv` files, not only from the cluster report. Applied to the thesis:

| item | was | now | reason |
| --- | --- | --- | --- |
| Table tab:arms SCI | 0.475 ± 0.042 | 0.476 ± 0.043 | exact per-seed counts 157/126/145 of 300; the earlier values came from 3-dp rounded per-seed values (section 2) |
| Table tab:arms CIV, MIL means | 0.445, 0.415 | 0.444, 0.414 | exact counts 152/125/123 and 143/119/111 |
| Table tab:phases, phase B | 0.402 ± 0.035 | 0.402 ± 0.029 | population s.d.; 0.035 was the sample s.d. |
| entropy ablation | 0.402 ± 0.035 → 0.419 ± 0.042 | ± 0.029 → ± 0.034 | population s.d.; delta +0.017 confirmed (results_summary.md's +0.035 is wrong) |
| Table tab:alpha | 0.866 ± 0.016, 0.243 ± 0.023 | ± 0.015, ± 0.022 | exact counts 255/266/258 and 80/64/75 |
| Table tab:kablation | K=3 0.505, K=18 0.524, K=6 best fixed 0.475 | 0.504, 0.523, 0.476 | exact counts 161/134/159, 152/161/158, 157/126/145 |
| ECO text | "0.020 in the main arm, 0.860 here" | means 0.069 and 0.863 | the old pair was seed 0 vs seed 0 |
| α = 0 vs flat | unpaired | +0.060 [+0.030, +0.091], p ≈ 4e-5, 900 pairs | same 300 deals (base seed 1,000,000) confirmed |
| Appendix B wall clock | flat 5–9 h; A 5–9, B 3–11, C 1.5–4 h | flat 11.7–18.2 h; A 7.4–16.3, B 3.4–10.9, C 0.3–10.8 h | sacct; HRL ranges are over all completed HRL jobs |
| throughput table | unspecified | total over the eight environments | komondor/bench.py |
| Table tab:phases, phase B margin | −2.89 ± 1.13 | −2.89 ± 1.12 | population s.d. 1.1234 (`main_arm/aggregate_phaseB`); the cluster report called 1.13 right, which it is not |
| Table tab:phases, phase A | ≈0.26, ≈−11.5 | ≈0.28, ≈−11.3 | old values were seed 0's last phase-A evaluation; now the mean over seeds of the last evaluations (0.26/0.30/0.28; −11.52/−12.08/−10.30), defined in the caption |
| phase-B tie | "0.402 against 0.403" for "the same comparison" | 0.403 is the best fixed goal of each seed, averaged (CIV/SCI/GLD: 0.4133/0.4200/0.3767) | fixed SCI at phase B is only 0.370 ± 0.046 |
| final goal entropy, switch rate (§6.6.1, §7.1, tab:ruledout) | 1.21–1.54 nats, 0.54–0.79 | 1.19–1.36 nats, 0.69–0.76 | the old ranges mixed definitions; now the mean of the last ten phase-B evaluations per seed, as in the entropy ablation (1.296) |
| transient collapse | "early in phase B" | in seeds 0 and 1 only (0.00 nats from 60k–180k and 40k–340k steps into phase B); seed 2 never below 0.63 | `main_ce005_seed*/eval_history.csv` |
| initialisation claim (§7.2) | unsupported | HRL science per seed 22.93 / 13.14 / 32.67 VP vs flat 1.62 / 1.83 / 1.90 | `main_arm/postC_eval_seed*`, `_pooled_flat_games.csv` |

Confirmed unchanged: phase-B margin −2.89 ± 1.13 (results_summary.md's −3.42 is seed 0 only),
Gate G-A values, all per-seed values of tab:arms, α = 0 budgets 7.0–7.9M, α = 1 guard at 350k/150k,
K-table differences, goal-effect definition (mean of per-seed spreads), periodic evaluation 20,000 / 50.

## 8. Figures and rounding (2026-11-21)

The six Chapter 6 figures were redrawn by `seven_wonders_eval/thesis_figures.py`
and checked value by value. Full record: `thesis_figures/CHECKS.md`. Sources:
`thesis_figures/PROVENANCE.md`.

- The flat learning curves and the headline goal counts were recovered from the
  original vector PDFs into `thesis_figures/`, because their raw logs exist only
  on the cluster.
- Three truncated values were corrected to the correct rounding:
  - the goal effect at α = 0.5: 0.406 → 0.407 (exact 0.40667);
  - learned − best fixed at K = 2: −0.025 → −0.026 (exact −0.02556);
  - learned − best fixed at K = 18: −0.047 → −0.048 (exact −0.04778).
- The old ablation figure drew the K = 6 best fixed goal at 0.475. The exact
  value is 0.4756, and the table already printed 0.476.

## 9. Phase-C stability guard (2026-11-22)

Code: `train_hrl.py`, `phase_c()` and `_quick_win_rate()`.

- **How the check works:** after every 25k-step block, the agent plays 60 games
  on fixed deals (base seed `eval_base_seed + 500000`), with deterministic
  manager and worker. The reference is one such measurement of the phase-B
  agent. A revert happens when `baseline - win > 0.05` at 2 consecutive checks.
- **Floating-point edge:** in float, a drop of exactly 3 games (5.0 pp) passes
  `> 0.05` when the reference is 12, 13, 14, 23, 24, 25, 31, 33, 35, 37, 39,
  41, 43, 45, 46, 47, 48, 50, 52, 54, 56, 58 or 60 games out of 60.
- **Noise:** the binomial s.e. of a 60-game rate is 6.3 pp at 0.4 and 6.5 pp at
  0.5. The 10 phase-C runs that were never reverted (main seeds 0 and 2,
  α = 0 ×3, α = 1 seed 2, K = 18 seed 1, K = 2 seed 1, K = 3 seeds 0 and 2) give:
  - s.d. of the change between consecutive checks: 5.0 pp (median |change|
    1.7 pp, 90th percentile 8.3 pp);
  - s.d. around their own level over the last 40 checks: 4.9 pp;
  - 7 single drops registered by the guard, 5 of them strictly > 5 pp, none
    followed by a second.
- **Main seed 1:** reference 29/60. Checks: 33 36 31 30 29 27 31 34 27 26 28
  30 26 26 28 24 26 29 32 32 27 32 24 22. It reverted on 24 and 22
  (−8.3 and −11.7 pp).
- **Reverts where a triggering drop was exactly 3 games:**
  - α = 1 seed 1: reference 13, drops 3 and 3;
  - K = 2 seed 2: reference 31, drops 3 and 6;
  - K = 3 seed 1: reference 24, drops 3 and 4.

  α = 1 seed 1 would not have reverted at that check under a strict > 5 pp rule.

## 10. Table composition and guard fix (2026-11-22)

- Table composition (Section 6.9): every number is checked in `multiagent/CHECKS.md`.
  There were 594 internal-consistency checks with 0 failures, plus
  cross-checks against `scaling.csv`, the robustness slice and
  `head2head.csv`. The raw per-game records were requested from Komondor.
- `train_hrl.is_stability_drop()` now requires strictly more than 0.05. The old
  direct comparison counted an exact 3-game drop for the 23 reference values
  listed in §9.

## 11. Cluster report 2026-11-22 (commit 6cfa55d, local on the cluster)

- **Flat curves:** match the recovered curves exactly (18/18 values, 4 dp).
- **Goal logs:** pooled counts match exactly (18/18 cells). Per seed:
  - seed 0 is 83.8% CIV;
  - seed 1 plays SCI 285, MIL 289 and GLD 184 of 300 in ages 1, 2 and 3;
  - seed 2 plays MIL 300, WON 290 and SCI 269 of 300 in ages 1, 2 and 3.

  Seed-2 totals are MIL 302, WON 293, SCI 272 of 900. The old text "seeds 1 and
  2 are led by MIL and SCI" was therefore wrong for seed 2 and was corrected.
- **Table composition:** per-game records never existed. The single-agent and
  one-of-each rows use the seed-0 agents. Section 6.9 now says so and describes
  the seat rotation exactly.

## 12. Commit 6cfa55d pulled (2026-11-22)

- The figures now read the raw files. Fig. 6.3 is byte-identical. Fig. 6.1
  draws every evaluation, and its drawn vertices equal the raw smoothed values.
  The recovered CSVs agreed within 4e-6 (flat) and exactly (goals).
- Results introduction: the sentence about values read back from figures was
  removed.
- `komondor/multiagent_eval.py`: the scaling evaluation pools seeds 0, 1 and 2
  (200 games each, seat 0). §6.9 now says the cross-check pools all three
  seeds.
- `komondor/composition_eval.py` confirms the C3 scheme: agents i % 3,
  min(n, 4) rotations, seat (j + r) mod n, base seed 4,000,000 + r·100,000.

## 13. Review of 2026-11-24 (termination, LR, entropy, margin, alpha = 0, seed-level tests)

All numbers come from `review_2026-11-24/analysis.py`, and its output is in
`review_2026-11-24/RESULTS.md`.

- **Termination.** Phases A and B stop by the slope criterion (`converged.json`:
  patience 3, window 60, min slope 0.4, constant LR 3e-4, cap 10M per phase).
  Phase C has `patience 0` in `run_config.json`, which means no convergence test. It
  runs `timesteps // block` = 2M / 25k = 80 blocks at a constant 9e-5. The detector
  needs 60 evaluations and then 3 confirmations, so the earliest stop is 62
  evaluations (1.24M). Phase B of seeds 1 and 2 stopped after 62 and 63.
- **End of phase C** (60-game checks, OLS over the last 40 checks):
  - seed 0: −5.81 pp/1M, 95% CI [−10.72, −0.90];
  - seed 2: +2.45 pp/1M, CI [−3.35, +8.24].
- **Phase B → final, same 300 deals:**
  - seed 0: 0.397 → 0.507;
  - seed 1: 0.370 → 0.370 (reverted);
  - seed 2: 0.440 → 0.567.

  The margins are −3.42 → +0.71, −3.92 → −3.92, and −1.32 → +1.49.
- **Goal entropy.**
  - End of phase B, last ten periodic evaluations: 1.333, 1.363, 1.191 nats; switch rates 0.757, 0.744, 0.693.
  - Final agents (post-C goal logs, 900 decisions): 0.484, 1.251, 1.230 nats; switch rates 0.207, 0.895, 0.990.
  - Seed 0's final entropy is below the code's 0.5-nat collapse threshold (`COLLAPSE_ENTROPY_NATS`).
- **Margin reference.** The greedy self-mirror scores 0.326 win and −4.21 margin (500 games). The table caption's "approximate parity" was wrong and was replaced.
- **Seed-level tests** (exact two-sided permutation with 20 splits, so the minimum p is 0.10; Welch's t-test computed with the standard library):
  - HRL vs flat, win rate: p_perm = 0.10, Welch t = −5.52, df = 2.08, p = 0.029.
  - HRL vs flat, margin: p_perm = 0.10, Welch p = 0.028.
  - α = 0 vs flat, win rate: p_perm = 0.10, Welch t = 4.42, df = 3.67, p = 0.014.
- **α = 0 arm.**
  - Ledgers: 7.70M, 7.04M, 7.86M.
  - Last ten periodic evaluations of phase B: 0.830, 0.856, 0.908. Flat, last ten: 0.814, 0.808, 0.808. These use different deal sets and are not paired.
  - Phase-C checks rose from the references 49, 48 and 45 of 60 to last-ten means of 0.885, 0.860 and 0.890.
  - The source of the advantage was not investigated, and the thesis says so.
- **Not in the thesis.** The flat headline evaluates `best_model` (the best periodic margin). The HRL final agents of seeds 0 and 2 are the last phase-C weights, because phase C keeps no best checkpoint.

## 14. Full TDK review (2026-11-24)

- **Deal share of variance** (`review_2026-11-24/RESULTS.md` §7).
  - Flat vs HRL, per-game margins on the 900 shared deals: correlation 0.065, so pairing removes 6.5% of the variance.
  - Flat vs α = 0: correlation 0.359, removing 35.8%.
  - The claim "the deal is the dominant source of variance" was therefore removed from §5.1.
- **Evaluation deal sets** (code). These are all disjoint from the headline set, so the corrected §5.1 wording still holds.
  - Flat periodic evaluations: seeds `seed + 10,000 + step + episode`.
  - HRL periodic evaluations: the fixed set at base 1,250,000.
  - Phase-C checks: base 1,500,000.
  - Headline: base 1,000,000 (300 games).
- **Action encoding** (`seven_wonders_rl/action_space.py`): build, wonder and discard are 0, 1 and 2, and index = 3c + u.
- **Phase-A row of Table 6.6:** the last periodic evaluations are 0.26, 0.30 and 0.28 (mean 0.28), with margins −11.52, −12.08 and −10.30 (mean −11.3).
- **Devices** (`run_config.json`):
  - Main arm: phase A on cuda; phase B on cpu and then cuda (the embedded worker on CPU); phase C on cpu.
  - α arms: all phases on cpu.
  - Appendix B was corrected to match.

## Snippet

```python
import csv, statistics as st
won = lambda p: st.mean(float(r['won']) for r in csv.DictReader(open(p)))
# e.g. [won(f'studies/data/robustness/night/flat_seed{s}/games.csv') for s in range(3)]
```

## 15. Decisions of 2026-11-24 (best checkpoints, faults, floats)

- **Evaluate every agent at its best checkpoint.** This is not yet in the thesis, which still reports the original numbers.
  - Phase C never saved per-block weights, so no best phase-C checkpoint exists for the original runs.
  - The final agents of main seeds 0 and 2, all α arms and all K arms that ran to block 80 are their last phase-C weights. Reverted runs are the phase-B agent.
  - From the 60-game check histories, the highest check win rate came at block 49 for seed 0 (0.583) and block 67 for seed 2 (0.650). Both are earlier than block 80, so the last weights are not the best ones.
- **Code changes** (tests: 194 pass, `tests/test_prune_checkpoints.py` needs Python 3.12):
  - Phase C saves `worker_best_c`/`manager_best_c`. This is the pair with the highest mean margin on the per-block 60-game checks (base seed 1,500,000). The phase-B agent counts as block 0, and a tie keeps the earlier pair.
  - The check margin is now recorded in the curve. Previously the phase-C rows held a placeholder 0.0 margin and 0.0 goal entropy. The entropy columns are now empty.
  - `phase_c_history.json` gains `margins`, `best` and `blocks_completed`. A resume refuses a state without `best`.
  - New `seven_wonders_hrl/checkpoints.py`: `evaluation_models()` returns the best phase-C pair when it exists, and otherwise the phase-A/B bests. `--phase eval` and both multi-agent drivers use it. The old staging copies `runs/hrl_postC_seed*` are no longer needed.
  - New `stage_phase_c.py` (repository root, because `komondor/` is gitignored). It copies a finished run's phase-A/B state into a fresh dir and never copies the post-C `worker.zip`/`manager.zip`.
  - New `--eval-out` option, so that several evaluations of one run dir do not overwrite `arms/`.
  - The default gate flat null is now `best_model.zip` instead of `final_model.zip`. The cluster reports which one the original gate used.
  - The multi-agent drivers now write per-seat records (`raw/`), with the training seed of each seat.
- **Rerun specification** (withdrawn on 2026-11-25, see §19):
  - It reruns phase C for 18 runs (main, α = 0, α = 1, and K = 2, 3, 18, with three seeds each).
  - It then re-evaluates the nine arms, the robustness slices, the multi-agent sweep and, if needed, the gate.
  - Output goes to `studies/data/bestC/`.
  - Check: evaluation is deterministic, so every rerun's phase-B reference must equal the original. The references out of 60 are 20, 29, 26 (main); 49, 48, 45 (α = 0); 13, 13, 7 (α = 1); 35, 25, 31 (K = 2); 25, 24, 19 (K = 3); 33, 25, 30 (K = 18).
- **Unchanged by the rerun:**
  - the flat arm, which already uses `best_model`;
  - the phase-B evaluations, which already use `*_best`: the entropy ablation, the phase-B row of Table 6.6, and the goal entropy at the end of phase B;
  - Gate G-A, unless its flat null used `final_model`.
- **Faults:** Appendix B §"Notes on two implementation faults" was removed from both documents.
- **Floats:** `[htbp]` in Chapters 3–7 and `[H]` in the appendices. Page counts are 67 (thesis) and 66 (TDK).

## 16. Correctness pass of 2026-11-24

Recomputed from the frozen files. Everything not listed here matched the text.

- **Goal use by age** (`main_arm/postC_eval_seed*/arms/learned-manager_goal_log.csv`, 300 games per seed):

  | seed | age 1 | age 2 | age 3 |
  | --- | --- | --- | --- |
  | 0 | CIV 1.000 | CIV 0.920, SCI 0.077 | CIV 0.593, SCI 0.377, GLD 0.030 |
  | 1 | SCI 0.950, MIL 0.050 | MIL 0.963 | GLD 0.613, CIV 0.153, MIL 0.107, SCI 0.103 |
  | 2 | MIL 1.000 | WON 0.967 | SCI 0.897, GLD 0.070 |
  | pooled | MIL 0.350, CIV 0.333, SCI 0.317 | WON 0.322, MIL 0.321, CIV 0.307, SCI 0.039 | SCI 0.459, CIV 0.254, GLD 0.238, MIL 0.038 |

  - "A wonder rush in age 2" (§6.7, §7.1) was not supported: pooled, age 2 splits evenly, like age 1. The text now says that ages 1 and 2 split almost evenly between three goals, because each seed contributes a different one. Age 3 shifts to science (46%), with civilian and guilds at about a quarter each and military below 4%.
  - No seed selects ECO in any of its 900 decisions.
- **Entropy ablation:** the end-of-phase-B goal entropy, as the mean of the last ten evaluations, is 1.2957 nats in the main arm (1.333, 1.363, 1.191) and 1.2972 at c_e = 0.20 (1.260, 1.242, 1.390). The text now names the arms.
- **Guard noise sentence (§6.5).** "Seven single drops, five of them by more than five points" counted two exact five-point drops under the old floating-point comparison. That contradicts the stated rule. It now reads "five checks fell more than five points below the reference without a second drop following" (§9).
- **Still affected by the old comparison, resolved by the rerun:** α = 1 seed 1 reverted on two exact three-game drops (§9). §6.10.2 says it "triggered the stability guard", which is literally true. The rerun uses the strict rule.
- **Per-seed science** (§7.2): HRL 22.93, 13.14 and 32.67 VP; flat 1.62, 1.83 and 1.90 VP. This matches the text.
- **Table composition** (§6.9): 23 mixed compositions, with the flat agent ahead in 19. The other four differ by at most 0.021, and three of them are seven-player tables. "Two agents of one arm together" refers to the combined win rate, and it holds at every table size. All of this matches the text.

## 17. Bibliography verification (2026-11-24)

Each of the 28 entries was resolved against an authoritative record:
- arXiv API for the 16 entries with arXiv IDs;
- Crossref for DOIs and title searches;
- the PMLR, NeurIPS and JMLR pages, and the HAL record.

Each citation was also checked against the cited paper's own text. Sources: the arXiv preprints, the authors' and SciTePress PDFs, and `literature/` where it has a text layer. Eight PDFs in `literature/` are image-only.

**Metadata errors, fixed in both `.bib` copies:**
- `niel2018dungeon`, `niel2018rts`: the first author is **Remi Niel** (Crossref), not "Sander Niël".
  - The dungeon paper is IEEE SSCI 2018, pp. 1159–1166, doi 10.1109/SSCI.2018.8628914.
- `paolini2024zeusai`: there are four authors (Paolini, Moreschini, Veneziano, Iraci). IEEE CoG 2024, pp. 1–4, doi 10.1109/CoG60054.2024.10645555.
- `godlewski2023twostep`: the arXiv preprint was published as Bull. Pol. Acad. Sci. Tech. Sci. (2024), e151376, doi 10.24425/bpasts.2024.151376. The publisher registers no volume number.
- `robilliard2014sevenwonders`: the published version is Springer CCIS, *Computer Games* (eds. Cazenave, Winands and Björnsson), 2014, pp. 64–77, doi 10.1007/978-3-319-14923-3_5. HAL hal-01406496 is the same paper. The CCIS volume number could not be verified, so it is omitted.
- `silver2017alphazero`: changed from the arXiv preprint to the peer-reviewed *Science* 362(6419):1140–1144 (2018), doi 10.1126/science.aar6404. The key is unchanged.
- **Added:**
  - DOIs: Dietterich (10.1613/jair.639), Bacon (10.1609/aaai.v31i1.10916), Harb (10.1609/aaai.v32i1.11831), Huang (10.32473/flairs.v35i.130584);
  - PMLR volumes and pages: FeUdal (70, 3540–3549), UVFA (37, 1312–1320).
- **Consistency:** the mixed "(NIPS)"/"(NeurIPS)" suffixes were dropped. Proceedings are now "Advances in Neural Information Processing Systems N".
- **Verified unchanged:**
  - Sutton et al. 1999, Ng et al. 1999, Sutton & Barto 2018 and Efron & Tibshirani 1993;
  - Schulman et al. 2017 and 2016, Kulkarni et al., Nachum et al., Khorasani et al., Pastukhov, Towers et al. and Raffin et al.;
  - Henderson et al., Agarwal et al., Wilcoxon 1945 and Dayan & Hinton 1992.
  - Towers et al. (Gymnasium) is noted on arXiv as accepted at NeurIPS 2025 Datasets & Benchmarks. It is kept as arXiv until the proceedings entry can be checked.

**Citation contexts corrected:**
- Intro §1.1: Option-Critic (four-rooms, Pinball, Atari) and FeUdal (Atari, DeepMind Lab) are not only "robotic control and navigation" benchmarks. The text now says "navigation, robotic control, and Atari video-game benchmarks".
- §2.2 UVFA: the paper has no formal theory. "provide the formal justification" became a description of what UVFAs do, including generalisation to unseen goals, which is the paper's claim.
- §2.2 Pastukhov: the paper describes a six-level hierarchy of learned sub-goals, not "a sequence of intermediate sub-goals".
- §2.2 Godlewski & Sawicki: "two-step" is a curriculum (simplified game, then full game). The decomposition is a separate multi-agent setup with agents "specialized in distinct decision phases". The text now separates the two and says "phase" instead of "stage".
- §2.3 Robilliard et al.: the vague "tractable … reference point" became the paper's own result. MCTS was applied to the full rules with determinisation and gave "convincing results" against a rule-based AI and experienced humans.
- §4.2.3 MAXQ: "This is MAXQ's irrelevant-variable elimination" overstated the match. Hands influence the segment reward, so they fail MAXQ's strict (Max Node) irrelevance condition, and the text now says so.

**Confirmed from the papers' text:**
- Option-Critic: the termination gradient "tends to shrink options"; intra-option policies "quickly become deterministic"; both are countered by regularisers.
- Harb et al.: without a deliberation cost, options "terminate at every step".
- FeUdal: "no gradients are propagated between Worker and Manager".
- HIRO: non-stationarity is addressed by an off-policy correction that relabels.
- h-DQN: a binary goal mask is appended to the input, which is concatenation.
- Huang & Ontañón: masking is a valid policy gradient, a state-dependent differentiable function, and scales well where penalties fail.
- Khorasani et al.: a causal sub-goal graph and prioritised interventions.
- Agarwal et al.: "3–10 runs are prevalent".
- Henderson et al.: variance across runs makes results hard to interpret.
- Niel & Wiering: a behaviour hierarchy two layers deep, for keys, doors, navigation and combat. The RTS paper is hierarchical RL in a combat-focused RTS game.
- ZeusAI: "inspired by AlphaZero", MCTS with a Transformer, no human supervision.

## 18. Added citations (2026-11-24)

Each added paper was resolved on Crossref (or on the NeurIPS proceedings page, for PyTorch). Each is placed where the text names the concept or tool. Fields that could not be verified were left out: the PyTorch page range and the LNCS volume of the Slurm paper.

| Where | Concept | Added entry |
|---|---|---|
| §1.1 | credit assignment | Minsky 1961, Proc. IRE 49(1):8–30, doi 10.1109/JRPROC.1961.287775 (the origin of the credit-assignment problem) |
| §2.3 | Monte-Carlo tree search | Browne et al. 2012, IEEE TCIAIG 4(1):1–43, doi 10.1109/TCIAIG.2012.2186810 |
| §3.3 | POMDP | Kaelbling, Littman & Cassandra 1998, Artif. Intell. 101(1–2):99–134, doi 10.1016/S0004-3702(98)00023-X |
| §4.6 | Jensen–Shannon divergence | Lin 1991, IEEE Trans. Inf. Theory 37(1):145–151, doi 10.1109/18.61115 |
| §6.4 | exact permutation test | Pitman 1937, Suppl. J. R. Stat. Soc. 4(1):119–130, doi 10.2307/2984124 |
| §6.4 | Welch t-test | Welch 1947, Biometrika 34(1–2):28–35, doi 10.1093/biomet/34.1-2.28 |
| §5.4 | Singularity | Kurtzer, Sochat & Bauer 2017, PLOS ONE 12(5):e0177459, doi 10.1371/journal.pone.0177459 |
| App. B.1 | Slurm | Yoo, Jette & Grondona 2003, JSSPP 2003 (LNCS), pp. 44–60, doi 10.1007/10968987_3 |
| Table A.4 | PyTorch | Paszke et al. 2019, NeurIPS 32 |
| Table A.4 | NumPy | Harris et al. 2020, Nature 585(7825):357–362, doi 10.1038/s41586-020-2649-2 |
| Table A.4 | SB3-Contrib maskable PPO | existing `huang2022masking`; the SB3-Contrib MaskablePPO implements this masking |
| §7.4 | learned goals, deeper hierarchies | existing `vezhnevets2017feudal`, `nachum2018hiro` (learned goals) and `pastukhov2025sokoban` (six-level hierarchy) |

Left uncited on purpose:
- textbook terms such as OLS, entropy, the binomial standard error and cosine similarity;
- the pilot t-test in §5.2, because the variant used is not recorded;
- the *7 Wonders* rulebook (Bauza, Repos Production, 2010), which is a game manual, not a paper.

The bibliography now has 38 entries, all cited. Both documents compile with no warnings and no biber issues, at 68 pages each.

## 19. Repository clean-up (2026-11-25)

Phase C will not be rerun, so the code was returned to the behaviour that produced the reported numbers.
- **Phase C:** saves no best checkpoint. The post-C agent is the final phase-C weights, evaluated through the `runs/hrl_postC_seed*` staging copy.
- **Removed:** `seven_wonders_hrl/checkpoints.py`, `stage_phase_c.py` and `--eval-out`.
- **Multi-agent drivers and harness:** back to the thesis version.
- **Gate default:** the flat null is `final_model.zip` again, as originally.
- **Kept from commit 804d304:** the stability guard's "more than five points" comparison (`is_stability_drop`), which matches thesis Section 4.5.
- The thesis does not claim that every agent is evaluated at its best checkpoint, so no text changes.

**Script defaults now equal the recorded thesis protocol.** They come from `flat_conv/*/run_config.json` and `main_arm/train_seed*/run_config.json`, and they used to need flags.
- `train_ppo.py`: cap 10M, patience 3, constant learning rate.
- `train_hrl.py`:
  - budgets of 10M, 10M and 2M for phases A, B and C;
  - patience 3 for A and B and 0 for C;
  - constant learning rate;
  - evaluation every 20k steps on 50 games.
- `--vec-env` stays `dummy`, because it is portable and changes only speed.

**Gate fix.** A flat null of exactly 0 made `format_report` crash, because the ratio was `None`. No thesis number is affected, since the real nulls were 0.0018 bits.

**Checks:**
- All 179 remaining tests passed on the edited code before `tests/` was deleted. The three calibration tests failed only because their CSVs had moved, and the check rerun on the moved CSVs still holds: the slopes are +1.91, +2.50 and +2.53 VP/1M, and no pilot is stopped.
- Every entry point ran on tiny budgets: the evaluation CLI, flat training, HRL phases A, B and C, the gate, the nine-arm evaluation, `aggregate_runs` and the engine CLI.
- The six figures regenerate pixel-identically after the style helpers moved into `thesis_figures.py`.

**Removed:**
- the design documents HRL.md, PLAN.md, StateSpace.md, ActionSpace.md and Thesis.md, and the draft thesis_intro.md;
- literature/, the rulebook PDF and 7Wonders.drawio;
- studies/results_summary.md (superseded) and baseline_results.md (duplicate of `baseline_*/summary.md`);
- prune_checkpoints.py and tests/;
- the unused modules figures, hrl_figures, compare_figures and validate;
- the edit log and the obsolete rerun specification.

Code comments that referred to the deleted documents now cite thesis sections.

**Moved:**
- `notes/`: convergence_protocol.md, the only record of the Table 5.2 calibration; reward_function_study.md, with the 85% figure of §3.5; card_data_audit.md;
- `calibration/`: the 3.2M pilot curves of §5.2.

## 20. Figure 6.1 in the rliable style, black text on all figures (2026-11-25)

**Figure 6.1.** It now shows the mean over the three seeds with a pointwise 95% percentile bootstrap confidence interval over the seeds. This is the interval estimate of Agarwal et al. (2021), the rliable library.
- Before aggregation, each seed's curve is smoothed over nine evaluations, as before, and put on a 20k-step grid.
- With one task, rliable's stratified bootstrap resamples the seeds with replacement. With three seeds, all 27 equally likely resamples are enumerated (`bootstrap_band` in `seven_wonders_eval/thesis_figures.py`).
- The lowest resample has probability 1/27 ≈ 3.7%, above 2.5%, so the 95% interval equals the per-point range of the seeds. With three values, the interquartile mean equals the mean.
- The curves cover the steps that all three seeds reach: up to 4.24M for the flat arm and 3.70M for HRL. The per-seed lines that extended HRL seeds 0 and 2 to 6.6–6.7M are no longer drawn.
- The caption in both documents now describes this and cites `agarwal2021precipice`.

**Black text.** All text on the six figures is now black (`TEXT = "#000000"`): titles, axis labels, tick labels, legends, value labels and the in-bar percentages of Figure 6.3, which were white. Lines, bars and error bars keep their colours.

**Builds.** Both documents compile with no warnings and 38 bibliography entries; the thesis has 69 pages and the TDK 68. One failed build on 2026-11-25 was caused by a damaged biber cache in the macOS temporary folder (biber exit 25, no message). Deleting the cache fixed it.

**Update (same day): longer curves and units in brackets.**
- **Curve length:** Figure 6.1 now continues each arm's curve while at least two seeds have data (`MIN_SEEDS = 2`). Both curves end at the same step count, 5.18M, which is the last step that two seeds of each arm reach. With 18 steps per episode in both arms, that is about 288,000 episodes each.
- **Seeds per segment:**
  - flat: three seeds to 4.24M, then seeds 0 and 2;
  - HRL: three seeds to 3.70M, then seeds 0 and 2. HRL's second-longest seed reaches 6.60M, but the common end is set by the flat arm's 5.18M.
- **Two-seed segments:** they are no longer drawn differently; each arm is one solid line. The caption still states that beyond 4.24M (flat) and 3.70M (HRL) the mean and band use two seeds. A mean over a different set of seeds can jump where a seed drops out (HRL seed 1, the weakest, ends at 3.70M). With two seeds, the bootstrap interval again spans their range (4 resamples, 1/4 at each extreme).
- **Units:** every axis with a unit now shows it in square brackets: Win rate [%], Environment steps [millions], Share of goal choices [%], Victory points per game [VP], Intrinsic reward weight α [–] and Manager decision frequency [decisions per game]. Categorical axes have no unit: game age, scoring category, and the arm and condition names.
- **Page counts:** the thesis has 70 pages and the TDK 69, with no warnings and 38 bibliography entries.
- **Caption shortened** to "Learning curves of the flat and the hierarchical arm." The method of the figure is no longer stated in the thesis text: mean over the available seeds, rliable 95% bootstrap band, two seeds beyond 4.24M (flat) and 3.70M (HRL), common end at 5.18M. It is recorded here and in `bootstrap_band`. Page counts: the thesis has 68 pages and the TDK 67.

## 21. Per-VP reward weights and science income under every directive (2026-11-27)

**Per-VP weight of the normalised worker reward** (`seven_wonders_hrl/goals.py`).
- One VP of the active goal's sub-score earns α/s_g. One VP of margin earns (1−α)/s_ext, with s_ext = 2.617.
- At α = 1/2 their ratio is s_ext/s_g:

  | goal | MIL | SCI | CIV | ECO | WON | GLD |
  |---|---|---|---|---|---|---|
  | weight | 2.89 | 8.84 | 3.82 | 4.15 | 4.15 | 6.25 |

- "Equal weight at α = 1/2" (thesis §4.3) holds for the average magnitudes only. The scales s_g are mean absolute per-step changes, not standard deviations. s_SCI = 0.296 is the smallest, so SCI gets the largest weight.

**Science VP per game by arm** (`*/arms/<arm>_games.csv`, 300 games per seed), given as seeds 0, 1, 2 and their mean:

| arm | final (post-C) | end of phase B | α = 0 | α = 1 |
|---|---|---|---|---|
| fixed SCI | 21.73, 13.71, 31.35 → 22.26 | 12.41, 13.71, 23.30 → 16.47 | 1.92 | 25.49 |
| fixed CIV | 22.75, 13.86, 23.40 → 20.00 | 12.11, 13.86, 9.21 → 11.73 | 1.85 | 17.21 |
| fixed MIL | 21.37, 13.31, 22.51 → 19.06 | 11.94, 13.31, 9.89 → 11.71 | 1.90 | 15.84 |
| fixed GLD | 21.43, 13.07, 23.35 → 19.29 | 11.68, 13.07, 9.75 → 11.50 | 1.89 | 15.93 |
| fixed WON | 16.31, 11.18, 19.79 → 15.76 | 10.36, 11.18, 8.31 → 9.95 | 2.01 | 9.66 |
| fixed ECO | 4.93, 0.44, 19.02 → 8.13 | 0.92, 0.44, 0.94 → 0.77 | 1.95 | 5.61 |
| uniform | 17.08 | 10.04 | 1.91 | 13.66 |
| age schedule | 16.79 | 10.90 | 1.90 | 14.48 |
| learned manager | 22.93, 13.14, 32.67 → 22.91 | 12.26, 13.14, 18.31 → 14.57 | 1.92 | 22.01 |

**Reading.**
- In the final agents, every non-ECO directive yields 71–90% of the science income of the SCI directive. The learned manager (22.91) is barely above fixed SCI (22.26).
- The science specialisation is therefore a property of the worker, not of the manager's goal choice. This is consistent with the learned manager tying the best fixed goal and with the null result of the K ablation.
- At α = 0 science income is about 1.9 VP under every directive, so the habit comes from the intrinsic term.
- The data do not separate the two candidate mechanisms in that term: the increasing return of the quadratic science potential, and the 8.8× per-VP weight that the normalisation gives SCI. The α ablation removes both together.
- Applied to the thesis on 2026-11-27 (see below).
- **Applied on 2026-11-27 to both documents.**
  - §4.3: the scales are named s_ext and s_g, and the Remark gives equal weight "on average" plus the per-VP factors.
  - §6.7: the science income under each fixed directive.
  - §7.2: a paragraph on normalisation and the fixed-goal evidence.
  - §7.3: "and to the way its rewards are weighted".
  - §7.4: a new "Reward normalisation" limitation.
  - The `goals.py` docstring: the per-VP weights replace "subordinate".
  - Two phrases in §7.5 were shortened ("on this task"; "than it is under full information") so that Chapter 7 of the TDK still ends on a full page.
  - Page counts: the thesis has 68 pages and the TDK 68.
- **Conclusion, 2026-11-27.** After "every component was verified to work as designed." it now adds: "Only the hierarchy received a fine-tuning phase at a reduced learning rate. The α = 0 arm suggests that such a phase could also strengthen the flat baseline and widen the gap, but this was not tested." The repeated "and the step budgets were comparable" was removed from the next paragraph.
  - Evidence for "suggests": the α = 0 phase-C checks rose from 49, 48 and 45 of 60 to last-ten means of 0.885, 0.860 and 0.890 (§13).
  - The asymmetry favours the hierarchy, so it bears on the size of the gap, not on its sign.

## 22. Code readiness review (2026-11-27)

**Removed as leftovers of experiments that no reported result uses:**
- the `margin` and `win` reward variants: `score_margin_reward`, `win_loss_reward` and `make_reward`;
- `--reward` in both training scripts, with the worker's `extrinsic` switch and `MARGIN_SCALE`;
- the coarse three-goal set (`COARSE_GOALS`, `--coarse-goals`).

The shaped margin reward is now the only reward. It is the default of `SevenWondersEnv`, and `step()` computes no reward when none is passed, which is how the harness calls it.

**Dead code removed:**
- found by vulture and pyflakes, each checked by hand: `choose_discard_card`, `Resource.is_raw`/`is_manufactured`, `PointsIfAllStagesBuiltEffect`, `has_color`, `static_victory_points`, `resource_counter`, `resource_label`, `resources_to_text`, `legal_indices` and `segments_per_episode`;
- unused imports.

The `SevenWondersGame` annotations in `models.py` now import under `TYPE_CHECKING`.

**Kept on purpose.** Two `SpecialAbility` members that no base-game board grants stay, because the observation has one flag per enum member and removing them shrinks the observation and breaks the trained models. Removing them tripped the worker environment's dimension assertion, and they were restored with a comment.

**Comments rewritten:**
- bug-history narratives in `record_budget`, `load_phase_c_state`, `swap_env`, the best-margin restore and the flat run-dir guard now state the design rationale;
- the outdated "age-schedule reference" for phase-A scoring now says uniform goals per episode;
- "equal-budget" ledger wording is gone;
- the `--resume` help text now covers phases A, B and C;
- the evaluation CLI example points to `best_model.zip`;
- the `composition.sbatch` header now says 3–7 players and `--array=0-4`, and both sbatch files explain `komondor/python.sh`.

**Verification:**
- A behavioural fingerprint (flat, worker and manager environments on fixed seeds) is identical before and after: same rewards, same observation hash.
- pyflakes is clean, and vulture reports only framework hooks.
- All entry points run on tiny budgets: the evaluation CLI, flat training, HRL A, gate, B, C, eval and `--no-normalize`, `aggregate_runs`, both multi-agent drivers, the engine CLI and the figure script.
- `run_config.json` records the shaped reward, the constant learning rate, patience 3 for the flat run and phases A and B, and patience 0 for phase C.

## 23. Thesis synchronised with the TDK version (2026-11-27)

The TDK version is the reference. Its wording was copied into the thesis:
- §1.2: "(SMDP)" is defined.
- §3.3: the dimension equation is replaced by "has 5667 dimensions", and the two paragraph headings are removed.
- Table 4.1: the header reads "Dense".

All chapters, the bibliography and the figures are now identical in both documents. The only difference is the TDK abstract, because the thesis template has no abstract section.

Table 3.1's columns were rebalanced (0.12, 0.20, 0.14, 0.38) because the bold "Symbol" header overflowed by 1.2 pt at the thesis template's font size. The thesis then has only the template's two title-page boxes.

Page counts: the thesis has 67 pages and the TDK 68.
- **Abstract added to the thesis** (2026-11-27). `chapters/abstract.tex` is identical to the TDK's and sits after the title page and before the table of contents, as in the TDK. In the thesis main file only, the abstract is set with `\setstretch{1.25}` instead of the template's 1.43, so that it fits on one page with the keywords at 12 pt. The thesis has 68 pages and the TDK 68.

## 24. Tables simplified and Chapter 7 restructured (2026-11-28)

No numbers changed. Every value that was removed from a table is still given in the text or in another table.
- **Table 5.3**: the "Seeds" column (three in every row, and a dash for the non-learning baselines) is removed. The text above the table now says that all but the non-learning baselines use three seeds.
- **Table 6.2**: the "Per seed" column is removed. The caption now says that with three seeds the bootstrap interval equals the range of the seed means. The per-seed ranges stay in §6.4 ("0.370 to 0.567 against 0.790 to 0.817").
- **Table 6.7**: the "Per seed" column is removed.
- **Table 6.9**: the column order is now Source, greedy, flat, HRL, flat − HRL, with a double rule before the difference column. Figure 6.4 keeps its order (flat, HRL, greedy).
- **Chapter 7** now has three sections: 7.1 Main findings, 7.2 Limitations and 7.3 Future work.
  - The old §§7.1–7.3 and §7.6 (Conclusion) are merged into 7.1 with connector sentences. The opening summary comes from the old Conclusion.
  - Table 7.1 (alternative explanations) is now a paragraph that keeps every rule-out and its number.
  - Two sentences of the old Conclusion are dropped because they repeated the design paragraph and the mechanism.
  - The label `sec:discussion:mechanism` stays inside 7.1, so the reference in §6.10.2 now prints "Section 7.1".
  - New labels: `sec:discussion:findings` and `sec:discussion:future`.
- **Layout**: the last two lines of Chapter 5 spilled onto a page of their own in the thesis. To fix this, the Table 5.3 caption ends with "is evaluation only", and §5.4 drops ", not the neural network", because the next sentence already says that rollout collection dominates.

Page counts: the thesis has 66 pages and the TDK 68. Both build without overfull boxes, apart from the thesis template's two title-page boxes.

## 25. Final submission check (2026-11-28)

- **Abbreviation**: the first use of h-DQN in §2.2 now spells it out as "The hierarchical deep Q-network (h-DQN)". This is the method name in kulkarni2016hdqn. The second use, in §4.3, stays short. The change is in both documents.
- **Title**: the thesis title "…in the board game 7 Wonders" is the registered one and stays as it is. The TDK keeps its own title.
- **Topic declaration**: the author attaches it separately, so `\includepdf` stays commented out.
- **Percentages**: the remaining percentages in the text are shares of decisions, throughput figures and caption reference lines. They stay.
- **Author edit to the thesis `results.tex`** (18:35): the edit removed the paragraph heading "The budget was not the constraint." but left a brace-less `\paragraph`. That made LaTeX print a bold "T" followed by "able 6.5 gives …" on PDF page 32. The stray command is removed. The author's other edits to this file are thesis-only for now:
  - the "generated by script" sentence is removed;
  - the Table 6.1 caption no longer starts with "Frozen";
  - the Table 6.9 headers now read "Greedy" and "Flat".

The thesis has 66 pages and the TDK 68. There are no undefined references, and the only overfull boxes are the thesis template's two on the title page. All fonts are embedded and none are Type 3.

## 26. Code repository published as a single snapshot (2026-11-28)

- **Repository**: the GitHub repository now has one branch, `main`, and one commit. Its files are exactly those of the code archive: the five packages, the two training scripts, `komondor/`, `studies/`, `README.md`, `environment.yml` and `pyproject.toml`. The development history was removed. Commit hashes in the run records and provenance notes therefore refer to history that is not part of the repository, and the README says so.
- **Pointers to the thesis folders**: these folders are not in the repository, so three files were edited.
  - The README names the thesis by its registered title and draws the figures into `figures/`.
  - `seven_wonders_eval/thesis_figures.py` now writes to `figures/` by default. It draws the same six figures as before.
  - `thesis_figures/PROVENANCE.md` and the docstring of `extract_from_pdf.py` no longer give commands that use the thesis folders or the removed commit.
- **Thesis footnote**: §1.1 now has a footnote on the sentence that introduces the environment, the baseline, the hierarchy and the protocol. It reads "The source code and data are available at https://github.com/varcacyne/Thesis_MSc." It is in both the thesis and the TDK. The thesis still has 66 pages and the TDK 68, and both build without errors.
