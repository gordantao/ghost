#!/bin/bash
#SBATCH --job-name=ghost_eval
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --partition=a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.9
export PYTHONPATH=/work/users/g/t/gtao/ghost_branches/combined/src PYTHONUNBUFFERED=1
PY=$HOME/.conda/envs/ghost_env/bin/python
$PY -c 'import ghost; print("ghost from", ghost.__file__)'
$PY -m ghost.cli score --runs "$R" --out "$R/${OUT:-scores_v2}" ${SCORE_ARGS:-}
[ -n "${SKIP_CAL:-}" ] || $PY -c "from pathlib import Path; from ghost.calibration import calibration; calibration(None, Path('$R'), Path('$R/calibration_v2'), 16, 32, None, 'auto')"
