#!/bin/bash
#SBATCH --job-name=p4-stageTrain
#SBATCH --partition=rtx2080
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=40:00:00
#SBATCH --output=/data/topovlm/slurm_logs/%j-p4_stage_train.out
#SBATCH --error=/data/topovlm/slurm_logs/%j-p4_stage_train.err

# Stage, convert and train inside one allocation, so slurm may pick any node in the partition.
#
# The two steps cannot be separate jobs unless the node is pinned: `/scratch` is local, so a
# training job scheduled onto a different node than the one that staged would find nothing there
# and copy 356 GB again. Pinning is what the separate scripts do, and it costs the queue --
# a pinned job waits for one node while seven identical ones sit free. Doing both here trades
# that away: the allocation is held during the staging hour, but any 2080 node will serve.
#
#   CONDITION      embedding directory suffix (nocot, cot_fixed, ...)
#   RUN_NAME       checkpoint name
#   STAGE_DIR      node-local target; whichever node runs this creates its own copy
#   CLIP / EPS     recipe settings (Appendix C)
#   AMP            fp32 on Turing -- these cards have no bf16 units
#   SUMMARY_CHUNK  required here: at 78 tokens a 2,612-step demonstration needs 21 GB without it
#   NEEDED_GB      free space the guard demands
#
# Whether this is faster than a 24 GB card depends on how much of the data the node's page cache
# can hold, which depends on who else is on it. The arithmetic is about 3.5x slower here
# (measured 0.992 ms/frame against a 4090's 0.27), so it wins only when reading nearly vanishes.

set -euo pipefail

source /home/jonghoon/miniconda3/etc/profile.d/conda.sh
conda activate topovlm

cd /home/jonghoon/Projects/VLM_individual

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -n 65536

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "[slurm] $(hostname) | ${CONDITION:?CONDITION required} → ${STAGE_DIR:?STAGE_DIR required}"

ROOT="/data/topovlm/habitat/embeddings/pr2l_habitat_web_hd_${CONDITION}"
EXPECTED="${EXPECTED:-7824}"
COUNT=$(python - "$ROOT" <<'PYEOF'
import sys
sys.path.insert(0, "/home/jonghoon/Projects/VLM_individual")
from pathlib import Path
from pr2l.dataset import read_manifest
try:
    print(len(read_manifest(Path(sys.argv[1]))))
except Exception:
    print(0)
PYEOF
)
echo "[slurm] manifest trajectories ${COUNT} / ${EXPECTED}"
if [ "$COUNT" -ne "$EXPECTED" ]; then
    echo "[slurm] the encoding is incomplete. Training on a partial set would be silently wrong."
    exit 1
fi

NEEDED_GB="${NEEDED_GB:-400}"
FREE_GB=$(df -BG --output=avail "$(dirname "$STAGE_DIR")" 2>/dev/null | tail -1 | tr -dc '0-9')
STAGED_GB=$(du -sBG "$STAGE_DIR" 2>/dev/null | tr -dc '0-9' || echo 0)
echo "[slurm] local free ${FREE_GB} GB, already staged ${STAGED_GB} GB (need ${NEEDED_GB} GB)"
if [ "${STAGED_GB:-0}" -lt 100 ] && { [ -z "$FREE_GB" ] || [ "$FREE_GB" -lt "$NEEDED_GB" ]; }; then
    echo "[slurm] not enough local disk."
    exit 1
fi

free -g | head -2

python - "$CONDITION" "$STAGE_DIR" <<'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, "/home/jonghoon/Projects/VLM_individual")
from pr2l import dataset
from pr2l.train import stage_locally

condition, target = sys.argv[1], Path(sys.argv[2])
root = Path(f"/data/topovlm/habitat/embeddings/pr2l_habitat_web_hd_{condition}")
records = dataset.read_manifest(root)
print(f"[stage] {len(records):,} trajectories", flush=True)
stage_locally(records, root, target, workers=8)
PYEOF

python -m pr2l.convert_npy --root "$STAGE_DIR/embeddings/train" --workers "${SLURM_CPUS_PER_TASK:-8}"

CHECKPOINT="/data/topovlm/checkpoints/pr2l_phase4/${RUN_NAME:?RUN_NAME required}.pt"
RESUME=()
[ -f "$CHECKPOINT" ] && { RESUME=(--resume "$CHECKPOINT"); echo "[slurm] resuming: $CHECKPOINT"; }

CLIPARG=()
[ -n "${CLIP:-}" ] && CLIPARG=(--grad-clip "$CLIP")
CHUNKARG=()
[ -n "${SUMMARY_CHUNK:-}" ] && CHUNKARG=(--summary-chunk "$SUMMARY_CHUNK")

python -m pr2l.train train --condition "$CONDITION" --run-name "$RUN_NAME" \
    "${CLIPARG[@]}" --adam-eps "${EPS:-1e-8}" --amp "${AMP:-bf16}" --seed "${SEED:-0}" \
    "${CHUNKARG[@]}" --stage-to "$STAGE_DIR" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" --prefetch 2 "${RESUME[@]}"
