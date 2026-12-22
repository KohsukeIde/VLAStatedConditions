#!/usr/bin/env bash
# Appendix B.1: how much the benchmark's own official initial states vary,
# per task. No policy is loaded and no rollout is run. Writes into OUT_DIR
# (default: results_state_variation under the current directory).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-$PWD/results_state_variation}"
mkdir -p "$OUT_DIR"

export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1 ROBOSUITE_LOG_FILE=/dev/null
export TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_DISABLE=1

STAMP=$(date +%Y%m%d_%H%M%S)
python3 "$HERE/official_state_variation.py" \
  --suite libero_object \
  --rs-idx "${RS_IDX:-10}" \
  --tasks "${TASKS:-0-9}" \
  --out-json "$OUT_DIR/official_state_variation_${STAMP}.json" \
  --out-md "$OUT_DIR/official_state_variation_${STAMP}.md"

echo "STATEVAR_DONE $STAMP"
