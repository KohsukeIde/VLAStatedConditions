#!/usr/bin/env bash
# Scripted-controller check (task 0 by default): runs the privileged scripted
# reference through the same environment variables the evaluation jobs used,
# to confirm the shift/recovery gates against a non-learned controller.
# Writes into the current directory.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REF_TASK="${REF_TASK:-0}"

export TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_DISABLE=1 MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1 ROBOSUITE_LOG_FILE=/dev/null

set -o pipefail
python3 "$HERE/scripted_reference.py" --task "$REF_TASK" 2>&1 | tee reference_live.log
status=${PIPESTATUS[0]}
echo "REFERENCE_JOB_EXIT status=$status"
exit "$status"
