#!/usr/bin/env bash
# Builds and gates the zero-update hybrid checkpoint directories, then runs
# the Step-0 normalization-pipeline inspection against them.
#
# The zero-update diagnostic asks how much of an adapted checkpoint's change
# in success is attributable to updated action/state normalization statistics
# alone, holding the policy weights at their base (unadapted) values. Each
# hybrid checkpoint recombines the base policy weights with one adapted
# dataset's normalization statistics (Z10 = updated state stats only, Z01 =
# updated action stats only, Z11 = both, Z00rot0 = neither, a rotation-only
# control).
#
# Prerequisites, in the working directory: pi05_libero_ckpt, the recorded datasets
# lerobot_data/libero_vla_genesis/curated_n200_task{0,5,8} and the three plain
# fine-tuning runs of each task (run_finetune.sh, training seeds 1, 2, 3), whose
# processor files supply the adapted statistics.
#
# This script only prepares and checks those checkpoint directories. Their
# evaluation runs through the same pinned replay used for the rest of the
# adaptation case study (experiments/states/scratch/run_pin_cert.sh) with
# POLICIES = pi05_libero_ckpt + zu_ckpts/t<TASK>_Z10 + zu_ckpts/t<TASK>_Z01 +
# zu_ckpts/t<TASK>_Z11 + zu_ckpts/Z00rot0, at action horizon 5, for tasks
# 0, 5 and 8; those items are part of the worklist (group C4, part zero_update).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASKS="${TASKS:-0 5 8}"
OUT_DIR="${OUT_DIR:-results_zero_update}"
CKPT_DIR="${CKPT_DIR:-zu_ckpts}"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHDYNAMO_DISABLE=1

mkdir -p "$OUT_DIR"

echo "STAGE build"
# shellcheck disable=SC2086
python3 "$HERE/make_zero_update_checkpoints.py" --root . --tasks $TASKS --out "$CKPT_DIR" \
  2>&1 | tee "$OUT_DIR/make_zero_update_checkpoints.log"
build_rc=${PIPESTATUS[0]}
[[ $build_rc -eq 0 ]] || { echo "STAGE build failed rc=$build_rc"; exit 1; }

echo "STAGE step0"
# shellcheck disable=SC2086
python3 "$HERE/inspect_normalization_pipeline.py" --root . --tasks $TASKS \
  --out-dir "$OUT_DIR" --hybrids "$CKPT_DIR" 2>&1 | tee "$OUT_DIR/inspect.log"
inspect_rc=${PIPESTATUS[0]}
[[ $inspect_rc -eq 0 ]] || { echo "STAGE step0 failed rc=$inspect_rc"; exit 1; }
if grep -qE "STEP0 .* ERROR" "$OUT_DIR/inspect.log"; then
  echo "STAGE step0 reported an ERROR row (see $OUT_DIR/inspect.log)"
  exit 1
fi

echo "ZERO_UPDATE_PREP_DONE tasks=[$TASKS] checkpoints=$CKPT_DIR"
