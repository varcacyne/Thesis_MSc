#!/bin/bash
# ---------------------------------------------------------------------------
# Table-size scaling and head-to-head evaluation.
#
#   sbatch --array=0-1 komondor/multiagent.sbatch
#
# Element 0: one learned agent against N-1 rule bots, N = 3..7, both arms.
# Element 1: a flat and a hierarchical agent at the same table with N-2 bots,
#            N in {3, 7}, both seat orders pooled.
#
# Evaluation only; no training. Seven-player games are roughly 2.3x the cost of
# three-player ones, so the scaling element is the longer of the two.
# komondor/python.sh is the cluster's wrapper that runs Python inside the
# Singularity container; elsewhere, call python directly (see README.md).
# ---------------------------------------------------------------------------
#SBATCH --account=c_rob_marl
#SBATCH --job-name=sw_multi
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2000
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
#SBATCH --output=/project/c_rob_marl/Thesis_MSc/komondor/logs/multi_%a_%A.out

set -uo pipefail
cd /project/c_rob_marl/Thesis_MSc

MODES=(scaling head2head)
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}

echo "=== $MODE  on $(hostname)  $(date -Is) ==="
komondor/python.sh komondor/multiagent_eval.py --mode "$MODE" --games 200
echo "exit=$?"
