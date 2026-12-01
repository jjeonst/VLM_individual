#!/bin/bash
#SBATCH --job-name=wm-blocked
#SBATCH --partition=rtx2080
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/data/topovlm/slurm_logs/%j-wm_blocked.out
#SBATCH --error=/data/topovlm/slurm_logs/%j-wm_blocked.err

# World model, stage 1: can a forward step's blocking be predicted before it is taken?
# `worldmodel/blocked_probe.py` has the method. No model is loaded; the time goes to reading the
# stored token embeddings of every fourth demonstration off /data (about 70 GB), then a few
# logistic regressions, so one rtx2080 is enough.
#
#   STEP=base      (default) mean-pooled features, probes trained on demonstrations
#   STEP=followup  spatial features (central 2x2 tokens, and the full 4x4 grid after a per-token
#                  PCA), probed on demonstrations; then frame summary / LSTM / baseline probes
#                  trained and tested on the policy's own rollouts, split by scene
#   PROBE_ONLY=1   skip feature extraction and refit on the features already on /data

set -euo pipefail
source /home/jonghoon/miniconda3/etc/profile.d/conda.sh
conda activate topovlm
cd /home/jonghoon/Projects/VLM_individual
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# One math-library thread per worker. Extraction runs 8 Python worker threads, and the grid
# features' per-frame projection otherwise starts a full BLAS thread pool inside each of them:
# job 69805 used 8.4 cores and crawled at 3.5 s per demonstration on a node shared with other
# jobs. With one thread each, dev01 does 100 demonstrations in about 10 s.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ "${STEP:-base}" = followup ]; then
    [ -n "${PROBE_ONLY:-}" ] || python -m worldmodel.blocked_probe spatial --workers 8
    python -m worldmodel.blocked_probe probe --sets vlm_center,image_center,vlm_grid,image_grid --tag _spatial
    python -m worldmodel.blocked_probe probe --train-on rollouts --sets summary,lstm,prev --tag _rollouts
else
    [ -n "${PROBE_ONLY:-}" ] || python -m worldmodel.blocked_probe features --workers 8
    python -m worldmodel.blocked_probe probe
fi
