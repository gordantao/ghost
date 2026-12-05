#!/bin/bash
# Methodology-review experiments on Longleaf, matched to the e160 cosine reference run
# (bdb2023_2025 cache, 160 epochs, cosine LR, default model):
#   1. Season holdout (#77): feature/season-holdout code (copied to ghost_branches/season-holdout),
#      one model per held-out season, then scoring.
#   2. Fixed 2.0 s horizon (#80, #110): a 20-frame cache, 5 cross-fit folds with main's code, scoring;
#      plus the e160 models scored over only their first 20 frames, for comparison.
# Run from anywhere on Longleaf: bash /work/users/g/t/gtao/ghost_adhoc/submit_review_experiments.sh
set -euo pipefail
REPO=/work/users/g/t/gtao/big_data_bowl
ADHOC=/work/users/g/t/gtao/ghost_adhoc
BRANCH=/work/users/g/t/gtao/ghost_branches/season-holdout
PY=$HOME/.conda/envs/ghost_env/bin/python
CACHE=data/processed/bdb2023_2025.npz
H20=data/processed/bdb2023_2025_h20.npz
TRAIN_ARGS=(--epochs 160 --lr-schedule cosine)
GPU=(--partition=a100-gpu --qos=gpu_access --gres=gpu:1 --ntasks=1 --cpus-per-task=4 --mem=32G)
cd "$REPO"
mkdir -p logs
export PYTHON=$PY PYTHONUNBUFFERED=1

# 1. Season holdout, with the branch's code ahead of the installed main checkout.
s_train=$(PYTHONPATH=$BRANCH/src RUNS=runs/season_holdout_e160_cosine \
    sbatch --parsable --export=ALL "$BRANCH/scripts/train_seasons.sbatch" --data "$CACHE" "${TRAIN_ARGS[@]}")
s_score=$(PYTHONPATH=$BRANCH/src RUNS=runs/season_holdout_e160_cosine \
    sbatch --parsable --export=ALL --dependency=afterok:"$s_train" "$BRANCH/scripts/score.sbatch")

# 2. Fixed 2.0 s horizon with main's code.
h_cache=$(sbatch --parsable --job-name=ghost_h20_cache --partition=general --ntasks=1 --cpus-per-task=2 \
    --mem=12G --time=0:30:00 --output=logs/%x_%j.out --error=logs/%x_%j.err \
    --wrap "$PY $ADHOC/make_horizon_cache.py $CACHE $H20 --frames 20")
h_train=$(RUNS=runs/bdb2023_2025_h20_e160_cosine sbatch --parsable --export=ALL \
    --dependency=afterok:"$h_cache" scripts/train_folds.sbatch --data "$H20" "${TRAIN_ARGS[@]}")
h_score=$(RUNS=runs/bdb2023_2025_h20_e160_cosine sbatch --parsable --export=ALL \
    --dependency=afterok:"$h_train" scripts/score.sbatch)
f_score=$(sbatch --parsable --job-name=ghost_first20 "${GPU[@]}" --time=1:00:00 \
    --output=logs/%x_%j.out --error=logs/%x_%j.err \
    --wrap "module load cuda/12.9 && $PY $ADHOC/score_first_frames.py runs/bdb2023_2025_e160_cosine --frames 20")

echo "season holdout: train $s_train -> score $s_score (runs/season_holdout_e160_cosine)"
echo "2.0 s horizon:  cache $h_cache -> train $h_train -> score $h_score (runs/bdb2023_2025_h20_e160_cosine)"
echo "e160 first 20 frames: $f_score (runs/bdb2023_2025_e160_cosine/scores_first20)"
