#!/bin/bash
# Table composition sweep (thesis Section 6.9): tables of 3 to 7 players, every
# agent mix that fits. One array element per table size.
#   sbatch --array=0-4 komondor/composition.sbatch
# komondor/python.sh is the cluster's wrapper that runs Python inside the
# Singularity container; elsewhere, call python directly (see README.md).
#SBATCH --account=c_rob_marl
#SBATCH --job-name=sw_comp
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2000
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
#SBATCH --output=/project/c_rob_marl/Thesis_MSc/komondor/logs/comp_%a_%A.out
set -uo pipefail
cd /project/c_rob_marl/Thesis_MSc
NS=(3 4 5 6 7)
N=${NS[$SLURM_ARRAY_TASK_ID]}
echo "=== composition sweep, ${N}-player, $(hostname), $(date -Is) ==="
komondor/python.sh komondor/composition_eval.py --players "$N" --games 240
echo "exit=$?"
