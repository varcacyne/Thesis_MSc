# Raw per-seat records: not available

`komondor/composition_eval.py` keeps the per-seat `SeatRecord` objects in memory
and writes only the aggregated `composition_<n>p.csv`. The harness it calls,
`seven_wonders_eval.multiagent`, writes nothing to disk and creates no run
directory. No per-game or per-seat records were therefore ever persisted for the
table-composition sweep, and none exist to copy here.

The aggregate rows in `../composition_{3,4,5,6,7}p.csv` cannot be recomputed from
stored data. Reproducing them requires re-running

    sbatch --array=0-4 komondor/composition.sbatch

which is deterministic given the base seed (4,000,000) and the seat-rotation
scheme described in `../PROVENANCE.md`. The scripts that produced the sweep are
tracked at `komondor/composition_eval.py`, `komondor/multiagent_eval.py`,
`komondor/composition.sbatch` and `komondor/multiagent.sbatch`, and the harness
at `seven_wonders_eval/multiagent.py`.

To make future sweeps auditable, `composition_eval.py` would need to write its
`SeatRecord` list per mix, for example to
`studies/data/multiagent/raw/<n>p/<n_ppo>f_<n_hrl>h_seats.csv`.
