# Provenance - ablation_k

Frozen on 2026-11-03 from the run directories named below. Code version at
freeze time: `1981b808d56f5c48e8bdbe3d2c8684a9df9a35f9`.

Every evaluation here uses the frozen harness at **base seed 1,000,000,
300 games per seed**, which is the same deal set as the flat headline
(`runs/flat_conv_seed*/final_eval_games.csv`), so all paired comparisons are
on identical deals.

Seed-level spread is the **population** standard deviation (ddof = 0), as
produced by `seven_wonders_eval.aggregate_runs`.

Real directory names (K = 6 is the main arm, in `studies/data/main_arm/`):

| K | decisions/game | training run dir | evaluation run dir |
| --- | --- | --- | --- |
| 2 | 9 | `runs/hrl_k2_seed<s>` | `runs/hrl_k2postC_seed<s>` |
| 3 | 6 | `runs/hrl_k3_seed<s>` | `runs/hrl_k3postC_seed<s>` |
| 6 | 3 | `runs/hrl_conv_seed<s>` | `runs/hrl_postC_seed<s>` |
| 18 | 1 | `runs/hrl_k18_seed<s>` | `runs/hrl_k18postC_seed<s>` |

Commands:

    bash komondor/submit_ablation_k.sh                         # training, K in {2,3,18}
    SW_K=<k> SW_EVAL_DIRS="runs/hrl_k<k>postC_seed0 ..." \
        sbatch --array=0-2 komondor/eval_hrl.sbatch            # evaluated AT ITS OWN K
