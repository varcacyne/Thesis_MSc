# Provenance - multiagent

Frozen on 2026-11-03 from the run directories named below. Code version at
freeze time: `1981b808d56f5c48e8bdbe3d2c8684a9df9a35f9`.

Unlike the other folders, these evaluations do **not** use the headline deal set
(base seed 1,000,000); see the base seeds and game counts below.

Seed-level spread is the **population** standard deviation (ddof = 0), as
produced by `seven_wonders_eval.aggregate_runs`.

Multi-seat evaluation: several learned agents at one table, rule bots in the
remaining seats. Agents of the same arm use different training seeds; seat
assignment is rotated across repeats.

Unlike the rest of `studies/data/`, these use **base seed 3,000,000
(head-to-head, scaling) and 4,000,000 (composition)**, 200 and 240 games
respectively, because they are not paired against the flat headline.

    sbatch --array=0-1 komondor/multiagent.sbatch     # scaling.csv, head2head.csv
    sbatch --array=0-4 komondor/composition.sbatch    # composition_{3,4,5,6,7}p.csv

Implementation: `seven_wonders_eval/multiagent.py`, drivers
`komondor/multiagent_eval.py` and `komondor/composition_eval.py`.
