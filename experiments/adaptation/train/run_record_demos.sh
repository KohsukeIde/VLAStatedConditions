#!/usr/bin/env bash
# Records 200 scripted-controller demonstrations for one LIBERO-Object task as
# a LeRobotDataset. Run once per task (TASK=0, then TASK=5, then TASK=8) for
# the adaptation case study, from the working directory that receives
# lerobot_data/ and outputs/. A task whose dataset exists is skipped.
#
# The dataset is written in the schema of HuggingFaceVLA/libero (the features are
# fixed in record_reference_demos.py). When a copy of that dataset's meta/info.json
# is in the Hugging Face cache (setup/checkpoints/fetch_checkpoints.sh downloads it),
# the recorder checks its embedded schema against it; otherwise it records with the
# embedded schema, which is the same schema.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK="${TASK:?Set TASK to 0, 5, or 8}"
ARM="${ARM:-curated}"
DATASET_NAMESPACE="${DATASET_NAMESPACE:-local}"
BASE_ROOT="${BASE_ROOT:-lerobot_data/libero_vla_genesis}"

export TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_DISABLE=1 MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1 ROBOSUITE_LOG_FILE=/dev/null

HF_CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
SCHEMA_INFO="${SCHEMA_INFO:-$HF_CACHE/datasets--HuggingFaceVLA--libero/snapshots/*/meta/info.json}"
SCHEMA_ARGS=(--schema-info "$SCHEMA_INFO")
if ! compgen -G "$SCHEMA_INFO" > /dev/null; then
  echo "RECDEMO_NOTE no cached HuggingFaceVLA/libero meta/info.json; recording with the embedded schema"
  SCHEMA_ARGS+=(--allow-embedded-schema)
fi
mkdir -p "$BASE_ROOT" outputs/logs

OUT_ROOT="$BASE_ROOT/${ARM}_n200_task${TASK}"
if [[ -f "$OUT_ROOT/meta/rs_cells_summary.json" ]]; then
  echo "RECDEMO_SKIP dataset exists $OUT_ROOT"
  exit 0
fi

echo RECDEMO_START task="$TASK" arm="$ARM" schema_info="$SCHEMA_INFO"

stdbuf -oL python3 "$HERE/record_reference_demos.py" \
  --arm "$ARM" \
  --episodes 200 \
  --suite libero_object \
  --task "$TASK" \
  --rs-idx 10 \
  --camera-size 256 \
  --fps 10 \
  --horizon 500 \
  --seed 0 \
  --repo-id "${DATASET_NAMESPACE}/libero-${ARM}-n200-task${TASK}" \
  --root "$OUT_ROOT" \
  "${SCHEMA_ARGS[@]}" \
  --overwrite 2>&1 | stdbuf -oL tee "outputs/logs/recdemo_${ARM}_task${TASK}_live.log"
status=${PIPESTATUS[0]}
echo "RECDEMO_EXIT=$status"
exit "$status"
