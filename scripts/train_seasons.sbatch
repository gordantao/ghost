#!/bin/bash
# Train one season-holdout model per array task on Longleaf: task 0 holds out
# the first season in SEASONS (trains on the rest), task 1 the second, ...
#   RUNS=runs/season_holdout sbatch scripts/train_seasons.sbatch --data data/processed/combined.npz
# Extra arguments are passed through to `ghost train`. Score with scripts/score.sbatch.
#SBATCH --job-name=ghost_train_season
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --partition=a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.9
PYTHON="${PYTHON:-$HOME/.conda/envs/ghost/bin/python}"
read -ra seasons <<< "${SEASONS:-2021 2022}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PYTHON" -m ghost.cli train --holdout-season "${seasons[$SLURM_ARRAY_TASK_ID]}" \
    --runs "${RUNS:-runs/season_holdout}" "$@"
