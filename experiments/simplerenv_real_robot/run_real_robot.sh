#!/usr/bin/env bash
# Run the SimplerEnv real-robot-ordering experiment end to end.
#
#   bash run_real_robot.sh [parity|reference|field|all|analyze]
#
# Without an argument every stage runs in order (parity, reference, field) and
# the analysis follows. "analyze" only parses, selects and analyzes existing
# results. Required environment variables:
#
#   ENV_PYTHON            Python of the SimplerEnv environment (SimplerEnv,
#                         ManiSkill2_real2sim, SAPIEN, Octo and RT-1 dependencies
#                         installed; see environment/simplerenv_versions.env)
#   SIMPLERENV_DIR        SimplerEnv checkout at the pinned commit, with its
#                         ManiSkill2_real2sim tree
#   RT1_CHECKPOINT_ROOT   directory holding the four RT-1 SavedModel directories
#   LANGEMBED_MODEL_PATH  Universal Sentence Encoder (large/5) model directory
#   TFHUB_CACHE_DIR       TFHub cache that holds the same model
#   HF_HOME               Hugging Face home whose hub cache holds
#                         rail-berkeley/octo-base and t5-base at the pinned revisions
#   OUTPUT_DIR            receives results.jsonl, results.json, parsed.json,
#                         selection.json and analysis.json
#
# Optional: GPU_ID (default 0), OCTO_SOURCE_DIR (added to PYTHONPATH when Octo
# is not installed as a package), OCTO_SNAPSHOT and T5_SNAPSHOT (default to
# the pinned snapshots under HF_HOME), VERIFY_CHECKPOINTS=1 (compare checkpoint
# and snapshot trees with checkpoint_hashes.json), RGB_OVERLAY_PATH.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE="${1:-all}"

: "${ENV_PYTHON:?set ENV_PYTHON to the python of the SimplerEnv environment}"
: "${SIMPLERENV_DIR:?set SIMPLERENV_DIR to the SimplerEnv checkout}"
: "${OUTPUT_DIR:?set OUTPUT_DIR to a writable directory}"
: "${GPU_ID:=0}"

# shellcheck source=environment/simplerenv_versions.env
. "$HERE/environment/simplerenv_versions.env"

if [[ "$STAGE" != "analyze" ]]; then
  : "${RT1_CHECKPOINT_ROOT:?set RT1_CHECKPOINT_ROOT to the RT-1 checkpoint directory}"
  : "${LANGEMBED_MODEL_PATH:?set LANGEMBED_MODEL_PATH to the Universal Sentence Encoder model directory}"
  : "${TFHUB_CACHE_DIR:?set TFHUB_CACHE_DIR to the TFHub cache directory}"
  : "${HF_HOME:?set HF_HOME to the Hugging Face home with the octo-base and t5-base snapshots}"
fi
HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
OCTO_SNAPSHOT="${OCTO_SNAPSHOT:-$HF_HUB_CACHE/models--rail-berkeley--octo-base/snapshots/$SE_OCTO_BASE_HF_REVISION}"
T5_SNAPSHOT="${T5_SNAPSHOT:-$HF_HUB_CACHE/models--t5-base/snapshots/$SE_T5_TOKENIZER_HF_REVISION}"

mkdir -p "$OUTPUT_DIR"

run_stage() {
  local stage="$1"
  local verify=()
  if [[ "${VERIFY_CHECKPOINTS:-0}" == "1" ]]; then
    verify=(--verify-checkpoints)
  fi
  local overlay=()
  if [[ -n "${RGB_OVERLAY_PATH:-}" ]]; then
    overlay=(--rgb-overlay-path "$RGB_OVERLAY_PATH")
  fi
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
  export HF_HOME HF_HUB_CACHE TFHUB_CACHE_DIR
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export HF_HUB_DISABLE_TELEMETRY=1
  export WANDB_MODE=offline
  export TOKENIZERS_PARALLELISM=false
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.70
  export TF_CPP_MIN_LOG_LEVEL=1
  export OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export MKL_THREADING_LAYER=SEQUENTIAL
  export NUMEXPR_NUM_THREADS=1
  export PYTHONNOUSERSITE=1
  export PYTHONUNBUFFERED=1
  if [[ -n "${OCTO_SOURCE_DIR:-}" ]]; then
    export PYTHONPATH="$OCTO_SOURCE_DIR${PYTHONPATH:+:$PYTHONPATH}"
  fi
  "$ENV_PYTHON" -u "$HERE/run_episodes.py" \
    --stage "$stage" \
    --output-dir "$OUTPUT_DIR" \
    --simplerenv-dir "$SIMPLERENV_DIR" \
    --rt1-checkpoint-root "$RT1_CHECKPOINT_ROOT" \
    --langembed-model-path "$LANGEMBED_MODEL_PATH" \
    --tfhub-cache-dir "$TFHUB_CACHE_DIR" \
    --octo-snapshot "$OCTO_SNAPSHOT" \
    --t5-snapshot "$T5_SNAPSHOT" \
    --reference-controller "$HERE/reference/scripted_reference.py" \
    "${verify[@]}" "${overlay[@]}"
}

analyze() {
  "$ENV_PYTHON" -u "$HERE/parse_results.py" \
    --result "$OUTPUT_DIR/results.jsonl" \
    --output "$OUTPUT_DIR/parsed.json"
  "$ENV_PYTHON" -u "$HERE/select_conditions.py" \
    --parsed "$OUTPUT_DIR/parsed.json" \
    --output "$OUTPUT_DIR/selection.json"
  "$ENV_PYTHON" -u "$HERE/analyze.py" \
    --parsed "$OUTPUT_DIR/parsed.json" \
    --selection "$OUTPUT_DIR/selection.json" \
    --output "$OUTPUT_DIR/analysis.json"
}

case "$STAGE" in
  parity|reference|field)
    run_stage "$STAGE"
    ;;
  all)
    run_stage parity
    run_stage reference
    run_stage field
    analyze
    ;;
  analyze)
    analyze
    ;;
  *)
    echo "usage: $0 [parity|reference|field|all|analyze]" >&2
    exit 2
    ;;
esac
