#!/bin/bash
#SBATCH --job-name=heldout_eval
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.9
export PYTHONPATH=/work/users/g/t/gtao/ghost_branches/combined/src PYTHONUNBUFFERED=1
PY=$HOME/.conda/envs/ghost_env/bin/python
$PY -c "import ghost; print(\"ghost from\", ghost.__file__)"
$PY ../ghost_adhoc/heldout_eval.py "$@"
