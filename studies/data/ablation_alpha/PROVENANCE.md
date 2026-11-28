# Provenance - ablation_alpha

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
| `alpha{0,1}_seed<s>` | `runs/hrl_a{0,1}_seed<s>` | training record: budgets, config, convergence, phase-C history |
| `alpha{0,1}_seed<s>_eval` | `runs/hrl_a{0,1}postC_seed<s>` | nine-arm frozen evaluation of the post-phase-C agent |

`alpha = 0.5` is the main arm; its files are in `studies/data/main_arm/`.

Commands:

    SW_ARM=a0 SW_ALPHA=0 bash komondor/submit_ablation.sh      # training, chained A->B->C
    SW_K=6 SW_EVAL_DIRS="runs/hrl_a0postC_seed0 ..." \
        sbatch --array=0-5 komondor/eval_hrl.sbatch            # nine-arm evaluation
