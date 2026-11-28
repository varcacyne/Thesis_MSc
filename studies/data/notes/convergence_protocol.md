> Archived design-phase note. It is kept as the record behind numbers that the thesis reports. Mentions of HRL.md, PLAN.md, the rulebook PDF and tests/ refer to files removed in the repository clean-up of 25 November 2026.

# Run-to-convergence protocol (supersedes the equal-budget rule of HRL.md §7)

Date: 2026-09-04. Trigger: supervisor revision - *"everything needs to be run
until convergence."*

## 1. Why the old protocol cannot answer the question

HRL.md §7 fixed a common budget for both arms and compared win rates at that
budget. That design answers *"which method is ahead after N steps?"* - a sample
-efficiency question. It cannot answer *"which method is better?"*, because a
budget chosen before either curve is known can land anywhere on either curve.

It also turns out that the budget we chose lands in the middle of the flat arm's
learning. Measured on the three 3.2M baseline seeds:

| | last-15% block vs the 15% before it | trailing-60-eval slope |
|---|---|---|
| seed 0 | +10.15 → +11.17 VP (p ≈ 0.01) | **+1.91** VP / 1M steps |
| seed 1 | +10.75 → +11.42 VP (p ≈ 0.07) | **+2.50** VP / 1M steps |
| seed 2 | +10.48 → +11.64 VP (p ≈ 0.00) | **+2.53** VP / 1M steps |
| pooled | +10.46 → +11.41 VP, t = 4.58, **p < 0.001** | |

The flat baseline at 3.2M is still learning, and not marginally. Any HRL-vs-flat
claim made at that budget is a claim about two arbitrary mid-curve points.

(A single-exponential fit `w = W∞ − A·e^{−t/τ}` returns τ ≈ 0.6M and reports the
run as converged. That fit is wrong: forcing one time constant through a curve
with a fast early phase and a slow late one drives τ to the early phase and
flattens the tail by construction. The block test above is assumption-free and
disagrees with it, so the fit is discarded.)

## 2. The learning rate must be constant

Both trainers annealed linearly from 3e-4 to 3e-5 over `--timesteps`. Under that
schedule **every** run flattens near its budget, because the step size went to
zero. Convergence measured under a decaying rate is a property of the schedule,
not of the policy - and worse, the schedule is defined over the budget, so two
arms given different budgets get different schedules.

Convergence runs therefore use `--lr constant` (3e-4 throughout). Phase C keeps
its ×0.3 fine-tuning ratio, also constant.

## 3. Operational definition of convergence

At every evaluation, fit an ordinary least-squares regression of mean margin on
environment steps over the trailing `window` evaluations, and compute the
one-sided upper 95% bound on the slope. The run is converged when that bound
falls below `min_slope` for `patience` consecutive windows - i.e. when we can
rule out that the policy is still improving faster than `min_slope`.

Defaults, and what they cost:

| parameter | value | meaning |
|---|---|---|
| `--window` | 60 evaluations | 1.2M steps at `--eval-freq 20000` |
| `--min-slope` | 0.4 VP of margin per 1M steps | improvement rate treated as noise |
| `--patience` | 3 | consecutive windows that must agree |

**Why a slope and not "no new best evaluation".** A periodic evaluation is 40–50
games, so one margin carries an SE around 0.8 VP - several times the per-window
gain being measured late in training. A running-best rule hands the stopping
decision to that noise. Concretely, on baseline seed 0 the best *single*
evaluation landed at 1.80M, 1.4M steps before the end, even though its final
block is significantly better than the preceding one. Simulated at the measured
noise level on curves genuinely improving at 1 VP/1M steps:

| stopping rule | stops a still-improving run | detects a flat run |
|---|---|---|
| no new best evaluation | 199 / 200 | 200 / 200 |
| no new best 10-eval mean | 153 / 200 | 200 / 200 |
| **trailing slope (above)** | **2 / 200** | **200 / 200**, median 1.2M steps late |

The chosen defaults stop none of the three real 3.2M seeds, all of which are
still learning. This is pinned as a regression test
(`tests/test_convergence.py::test_defaults_do_not_stop_the_baseline_runs_that_are_still_improving`).

Best-model selection is unchanged and still uses the raw margin: the reported
number comes from the 300-game harness on disjoint seeds, which re-scores
whatever checkpoint was kept, so noise in selection cannot inflate a result.

`--timesteps` remains a hard cap. It is a safety stop, not a target; if a run
terminates at the cap rather than by the criterion, `converged.json` is absent
and the run **must be reported as not converged**.

## 4. What this changes about the claim

Running to convergence does not retire the sample-efficiency question, it adds
to it. Two numbers now come out of every pair of curves:

* **steps to convergence** - the sample-efficiency comparison HRL.md §7 wanted,
  now measured rather than assumed by picking a budget;
* **converged performance** - the asymptotic comparison, which the fixed-budget
  design could not make at all.

The equal-budget slice is still recoverable from the curves after the fact, so
nothing is lost. What changes is that the headline claim becomes asymptotic, and
the fairness condition becomes *both arms met the same convergence criterion*
rather than *both arms consumed the same steps*. Wall-clock and step cost are
reported alongside, since HRL now legitimately may cost more to reach the same
place.

## 5. Change to the phase-A reference schedule

Phase A had no manager, so HRL.md §8 scored the worker under the hand-written
`AgeSchedule` (ECO → SCI → CIV). That reference is degenerate: ECO's potential is
`treasury = coins // 3`, which makes discard-everything optimal, and a worker
obeying it discards 91–98% of age I and wins 0.000. A third of every phase-A
episode was therefore measuring the reference rather than the worker, so neither
best-model selection nor a convergence test could see the worker improve.

Phase A now scores the worker under `EpisodeUniform` over the goal set - which is
also the distribution the worker trains under, so the curve tracks the worker's
own objective. `AgeSchedule` remains phase B's comparator, which is where it
belongs: the learned manager has to beat it.

This is a change to a pre-registered evaluation choice and is recorded here
rather than folded silently into the results.

## 6. Resuming

Runs now last days rather than hours, so every phase must survive an
interruption. `--resume` continues from the newest checkpoint in the run
directory; without it, a directory that already holds checkpoints is refused
rather than silently overwritten. Pass it from the first launch - on an empty
directory it starts fresh and says so, so there is no reason to leave it off.

Three things had to change before that was true under this protocol.

**Phases B and C could not resume at all.** Only phase A had it, which was
tolerable while B and C were short fixed budgets. Phase B now restores from
`checkpoints_manager/`. Phase C now writes `worker_c.zip`, `manager_c.zip` and
`phase_c_state.json` (history, stability baseline, consecutive drops, completed
blocks) after **every** block, and resumes from the block it reached.

**Phase C could destroy its own stability fallback.** It wrote `worker_preC` and
`manager_preC` at the *start* of the phase - the models it reverts to when the
win rate drops more than 5 points twice running (HRL.md §7). Re-running an
interrupted phase C would have overwritten that fallback with a half-fine-tuned
model, so the revert would have restored the very state it exists to escape.
The `*_preC` files are now written once and never overwritten, and re-entering
an interrupted phase C without `--resume` or `--force` is refused.

**The budget ledger under-reported resumed phases.** An interrupted session
never reaches `record_budget`, so adding only the resumed session's delta loses
the earlier steps - this is what once logged 376k for a phase A that had really
run 1.6M. Phase A was already fixed; B and C now also record absolutely. A test
asserts that no resumable phase can call it relatively.

The convergence test itself is replayed from `eval_history.csv` on resume, so an
interruption does not reset the trailing window and hand a plateaued run a fresh
lease. Learning-rate position is restored by SB3 (`reset_num_timesteps=False`
adds the prior steps back into the schedule's denominator) - and under
`--lr constant` the question does not arise, which is a second reason to prefer
it here.

## 7. Cost

Measured throughput, 3 seeds in parallel: **26–30 environment steps/s per seed**
(the Python game engine, not the network, is the bottleneck).

| budget per seed | wall clock, 3 seeds in parallel |
|---|---|
| 3.2M (what we have) | ~33 h |
| 10M cap | ~4.3 days |

The flat arm needs a further ~7M steps of headroom before its cap; the HRL arm
needs phase A plus B plus C under the same rule. Plan for roughly a week of
wall clock per arm, and treat the caps as caps.
