# Provenance - ablation_entropy

Frozen on 2026-11-03 from the run directories named below. Code version at
freeze time: `1981b808d56f5c48e8bdbe3d2c8684a9df9a35f9`.

Every evaluation here uses the frozen harness at **base seed 1,000,000,
300 games per seed**, which is the same deal set as the flat headline
(`runs/flat_conv_seed*/final_eval_games.csv`), so all paired comparisons are
on identical deals.

Seed-level spread is the **population** standard deviation (ddof = 0), as
produced by `seven_wonders_eval.aggregate_runs`.

Both arms are evaluated **after phase B**, not after phase C: the entropy arm
was never fine-tuned. `main_ce005_seed<s>` is the main arm's phase-B evaluation,
which is the correct comparator.

| Folder | Source run dir | c_e^M |
| --- | --- | --- |
| `ent20_seed<s>` | `runs/hrl_ent20_seed<s>` | 0.20 |
| `main_ce005_seed<s>` | `runs/hrl_conv_seed<s>` | 0.05 |

Both branch from the same phase-A workers, so only the manager's training differs.

    SW_ARM=ent20 SW_ENT_COEF=0.20 sbatch --export=ALL --array=0-2 komondor/train_hrl_b.sbatch
