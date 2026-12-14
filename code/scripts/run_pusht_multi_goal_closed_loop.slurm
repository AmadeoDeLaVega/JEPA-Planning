#!/usr/bin/env bash
# Paired closed-loop CEM comparison of one and four goal photographs on PushT.
#
# Runs code/experiments/run_pusht_multi_goal_closed_loop.py as a five-task Slurm array, one task per
# seed bank (20261108-20261112), at most two at a time, on one GPU each.
# Each task writes results/pusht_multi_goal_closed_loop/seed_<seed>_job_<job>_<task>/
# and refuses to overwrite an existing directory.
#
# Usage (from the repository root, after docs/reproduction.md setup):
#   sbatch code/scripts/run_pusht_multi_goal_closed_loop.slurm
# Then aggregate the completed runs with
#   code/experiments/summarize_pusht_multi_goal.py --kind closed-loop
# (see docs/pusht_multi_goal.md or docs/pusht_goal_count_saturation.md).
#
# The partition, account, QoS and mail settings below are for the UMIACS
# Vulcan cluster. Change them before submitting on another cluster.
#SBATCH --job-name=jepa-multigoal-cem
#SBATCH --partition=vulcan-ampere
#SBATCH --account=vulcan-jbhuang
#SBATCH --qos=vulcan-medium
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-4%2
#SBATCH --output=slurm-pusht-multigoal-cem-%A_%a.out
#SBATCH --error=slurm-pusht-multigoal-cem-%A_%a.err
#SBATCH --mail-user=junru@umd.edu
#SBATCH --mail-type=BEGIN,END,FAIL
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
seeds=(20261108 20261109 20261110 20261111 20261112)
seed="${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
output="results/pusht_multi_goal_closed_loop/seed_${seed}_job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
exec .venv/bin/python code/experiments/run_pusht_multi_goal_closed_loop.py \
  --device cuda --seed "$seed" --output "$output"
