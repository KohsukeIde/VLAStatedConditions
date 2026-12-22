#!/bin/bash
# Length-matched filler control (the "padded" arm): SmolVLA and SmolVLA+ on the fixed
# 100-instance-per-suite subset of the seeded replication (experiments/liberoplus/pairedrng), three
# replicate seeds, CONDITION=padded, spread over the visible GPUs. Cells with an eval_info.json are
# skipped.
#
#   WORK_ROOT=... LIBERO_PLUS_ROOT=... bash run_padded.sh
#
# Reads pairedrng_ids_<suite>.json from PAIREDRNG_IDS_DIR (default $WORK_ROOT/results; written by
# pairedrng/pairedrng_setup.py). Checkpoints: SMOLVLA_CKPT and SMOLVLA_PLUS_CKPT, default
# ckpts/smolvla and ckpts/smolvla_plus under WORK_ROOT. NUM_GPUS, DRY_RUN=1 as in the matrix.
# Output: $WORK_ROOT/results/eval/pairedrng/<suite>/<policy>_r<rep>/padded/chunk_sel100/
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../eval/gpu_slots.sh"
WORK_ROOT="${WORK_ROOT:?set WORK_ROOT to a writable run directory}"
LIBERO_PLUS_ROOT="${LIBERO_PLUS_ROOT:?set LIBERO_PLUS_ROOT to the LIBERO-Plus checkout}"
IDS_DIR="${PAIREDRNG_IDS_DIR:-$WORK_ROOT/results}"
RENAME='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'

CELLS=$(mktemp "${TMPDIR:-/tmp}/padded_cells.XXXXXX")
trap 'rm -f "$CELLS"' EXIT
SUITES="${SUITES:-libero_object libero_spatial libero_goal libero_10}"
for suite in $SUITES; do
  idfile="$IDS_DIR/pairedrng_ids_${suite}.json"
  [ -f "$idfile" ] || { echo "missing $idfile (run pairedrng/pairedrng_setup.py first)" >&2; exit 1; }
  ids=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); v=d['ids'] if isinstance(d, dict) else d; print(json.dumps(v, separators=(',', ':')))" "$idfile")
  for pol in smolvla smolvla_plus; do
    case "$pol" in
      smolvla) ckpt="${SMOLVLA_CKPT:-$WORK_ROOT/ckpts/smolvla}" ;;
      smolvla_plus) ckpt="${SMOLVLA_PLUS_CKPT:-$WORK_ROOT/ckpts/smolvla_plus}" ;;
    esac
    for rs in "1 101" "2 202" "3 303"; do
      set -- $rs; rep="$1"; seed="$2"
      done_file="$WORK_ROOT/results/eval/pairedrng/$suite/${pol}_r${rep}/padded/chunk_sel100/eval_info.json"
      [ -f "$done_file" ] && continue
      printf 'WORK_ROOT=%q LIBERO_PLUS_ROOT=%q POLICY=%q POLICY_PATH=%q BACKBONE=smolvla RENAME_MAP_JSON=%q SUITE=%q ENV_TYPE=libero_plus CONDITION=padded FIRST=0 LAST=99 EPISODES=1 IDS_JSON=%q OUT_ROOT=pairedrng OUT_SUFFIX=%q CHUNK_TAG=sel100 LEROBOT_INSTANCE_SEED=%q bash %q\n' \
        "$WORK_ROOT" "$LIBERO_PLUS_ROOT" "$pol" "$ckpt" "$RENAME" "$suite" "$ids" "_r${rep}" "$seed" "$HERE/../eval/run_eval.sh" >> "$CELLS"
    done
  done
done
run_cells "$CELLS"
