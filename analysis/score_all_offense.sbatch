#!/bin/bash
#SBATCH --job-name=ghost_score_all
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --partition=a100-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd /work/users/g/t/gtao/big_data_bowl
module load cuda/12.9
$HOME/.conda/envs/ghost_env/bin/python /work/users/g/t/gtao/ghost_adhoc/score_all_offense.py runs/bdb2023_2025_e160_cosine
