#!/bin/bash
# Submit the full cross-fitting pipeline: 5 fold-training jobs, then scoring.
#   scripts/submit.sh                 (runs/default)
#   RUNS=runs/exp1 scripts/submit.sh --epochs 60
#   SPLIT=season RUNS=runs/season_holdout scripts/submit.sh   (one model per held-out season)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export RUNS="${RUNS:-runs/default}"
train_script=scripts/train_folds.sbatch
[[ "${SPLIT:-fold}" == season ]] && train_script=scripts/train_seasons.sbatch
jid=$(sbatch --parsable --export=ALL "$train_script" "$@")
sbatch --export=ALL --dependency=afterok:"$jid" scripts/score.sbatch
echo "training array $jid -> scoring into $RUNS/scores"
