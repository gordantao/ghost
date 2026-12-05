#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --partition=a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.9
export PYTHONPATH="$BRANCH_SRC" PYTHONUNBUFFERED=1
PY=$HOME/.conda/envs/ghost_env/bin/python
$PY -c 'import ghost; print("ghost from", ghost.__file__)'
$PY -m ghost.cli "$@"
