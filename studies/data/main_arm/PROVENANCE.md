# Provenance - main_arm

Frozen on 2026-11-03 from the run directories named below. Code version at
freeze time: `1981b808d56f5c48e8bdbe3d2c8684a9df9a35f9`.

Every evaluation here uses the frozen harness at **base seed 1,000,000,
300 games per seed**, which is the same deal set as the flat headline
(`runs/flat_conv_seed*/final_eval_games.csv`), so all paired comparisons are
on identical deals.

Seed-level spread is the **population** standard deviation (ddof = 0), as
produced by `seven_wonders_eval.aggregate_runs`.

| Folder | Source run dir | Contents |
| --- | --- | --- |
| `../ablation_entropy/main_ce005_seed<s>` | `runs/hrl_conv_seed<s>` | gate G-A, budgets, convergence, phase-C history, **phase-B nine-arm eval** (stored with the entropy ablation, which uses it as comparator; there is no `train_seed<s>` folder here) |
| `postC_eval_seed<s>` | `runs/hrl_postC_seed<s>` | **post-phase-C nine-arm eval** (the headline) |

Note: `runs/hrl_postC_seed*` is a staging copy whose `*_best` models are the
phase-C `worker.zip` / `manager.zip`. This is required because
`preferred_model()` prefers `*_best.zip`, which phase C never updates, so
evaluating `runs/hrl_conv_seed*` directly scores the phase-A worker and
phase-B manager.
