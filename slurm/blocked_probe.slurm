#!/bin/bash
#SBATCH --job-name=wm-blocked
#SBATCH --partition=rtx2080
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/data/topovlm/slurm_logs/%j-wm_blocked.out
#SBATCH --error=/data/topovlm/slurm_logs/%j-wm_blocked.err

# World model, stage 1: can a forward step's blocking be predicted before it is taken?
# `worldmodel/blocked_probe.py` has the method. No model is loaded; the time goes to reading the
# stored token embeddings of every fourth demonstration off /data (about 70 GB), then a few
# logistic regressions, so one rtx2080 is enough.
#
#   PROBE_ONLY=1   skip feature extraction and refit on the features already on /data

set -euo pipefail
source /home/jonghoon/miniconda3/etc/profile.d/conda.sh
conda activate topovlm
cd /home/jonghoon/Projects/VLM_individual
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

[ -n "${PROBE_ONLY:-}" ] || python -m worldmodel.blocked_probe features --workers 8
python -m worldmodel.blocked_probe probe
