#!/bin/bash
# OpenVLA-OFT-family checkpoint on LIBERO-Plus over an instance range, one condition, one process
# per chunk (the evaluator loads the model once and runs every instance of the chunk in-process).
#
#   WORK_ROOT=... LIBERO_PLUS_ROOT=... OPENVLA_OFT_ROOT=... \
#   LABEL=oft SUITE=libero_object CONDITION=shipped FIRST=0 LAST=15 bash run_oft_plus.sh
#
# LABEL is "oft" (moojink/openvla-7b-oft-finetuned-libero-<suite>) or "oftplus_sii"
# (sii-research/openvla-7b-oft-finetuned-libero-plus). CKPT is the checkpoint directory; by default
# ckpts/openvla_oft_libero_<suite> or ckpts/openvla_oft_plus under WORK_ROOT, the names
# setup/checkpoints/fetch_checkpoints.sh writes. It must be a local directory: the fold
# (fold/refold_oft_logs.py) identifies each process by the config backup line the evaluator prints
# for local checkpoints. Activate the OFT venv (setup/liberoplus_env/setup_oft_env.sh) first.
# Output: $WORK_ROOT/results/eval_oft/plus/<SUITE>/<LABEL>/<CONDITION>/chunk_<FIRST>_<LAST>/EVAL-*.txt
# and the process log $WORK_ROOT/outputs/logs/oftp_<LABEL>_plus_<SUITE>_<CONDITION>_<FIRST>_<LAST>.log.
# A chunk whose EVAL files already hold one outcome per instance is skipped (FORCE=1 reruns it).
# DRY_RUN=1 prints the command.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WORK_ROOT="${WORK_ROOT:?set WORK_ROOT to a writable run directory}"
LIBERO_PLUS_ROOT="${LIBERO_PLUS_ROOT:?set LIBERO_PLUS_ROOT to the LIBERO-Plus checkout}"
OPENVLA_OFT_ROOT="${OPENVLA_OFT_ROOT:?set OPENVLA_OFT_ROOT to the openvla-oft checkout}"
cd "$WORK_ROOT"

# Optional stability setting for the off-screen renderer (see experiments/liberoplus/eval/run_eval.sh).
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-33554432}" MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-1073741824}" MALLOC_TOP_PAD_="${MALLOC_TOP_PAD_:-268435456}"

LABEL="${LABEL:?}"; SUITE="${SUITE:?}"; TREE="${LIBERO_TREE:-plus}"; CONDITION="${CONDITION:-shipped}"
FIRST="${FIRST:?}"; LAST="${LAST:?}"; TRIALS="${TRIALS:-1}"; SEED="${SEED:-7}"
if [ -z "${CKPT:-}" ]; then
  case "$LABEL" in
    oft) CKPT="ckpts/openvla_oft_libero_${SUITE#libero_}" ;;
    oftplus_sii) CKPT="ckpts/openvla_oft_plus" ;;
    *) echo "set CKPT to the checkpoint directory for label $LABEL" >&2; exit 2 ;;
  esac
fi
case "$CKPT" in /*) ;; *) CKPT="$WORK_ROOT/$CKPT" ;; esac
[ -d "$CKPT" ] || { echo "checkpoint directory $CKPT not found (see setup/checkpoints/fetch_checkpoints.sh)" >&2; exit 2; }
export PYTHONPATH="$LIBERO_PLUS_ROOT:$OPENVLA_OFT_ROOT:${PYTHONPATH:-}" LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$LIBERO_PLUS_ROOT/.libero_config}"
export TORCHDYNAMO_DISABLE=1 MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-${CUDA_VISIBLE_DEVICES%%,*}}"
export PYTHONUNBUFFERED=1 ROBOSUITE_LOG_FILE=/dev/null PYTHONFAULTHANDLER=1
export FIRST LAST CONDITION LIBERO_TREE_PATH="$LIBERO_PLUS_ROOT"
export LIBERO_PLUS_LANGUAGE_INSTRUCTIONS="${LIBERO_PLUS_LANGUAGE_INSTRUCTIONS:-$HERE/../eval/language_instructions.txt}"

OUT="results/eval_oft/$TREE/$SUITE/$LABEL/$CONDITION/chunk_${FIRST}_${LAST}"
LOG="outputs/logs/oftp_${LABEL}_${TREE}_${SUITE}_${CONDITION}_${FIRST}_${LAST}.log"
if [ -n "${PAIREDRNG_OFT_SEED:-}" ]; then
  OUT="${PAIREDRNG_OFT_OUT:?set PAIREDRNG_OFT_OUT}"
  LOG="outputs/logs/pairedrng_oft_${LABEL}_${SUITE}_${CONDITION}_seed${SEED}_${CHUNK_TAG}.log"
  # Replication completion is the validated JSON published by the opt-in hook.
  if [ -f "$OUT/eval_info.json" ]; then echo "OFTP_SKIP $OUT/eval_info.json"; exit 0; fi
fi
have=$(cat "$OUT"/EVAL-*.txt 2>/dev/null | grep -c '^Success:' || true)
if [ -z "${PAIREDRNG_OFT_SEED:-}" ] && [ "${have:-0}" -ge $(( (LAST - FIRST + 1) * TRIALS )) ] && [ "${FORCE:-0}" != 1 ]; then
  echo "OFTP_SKIP $OUT holds $have outcome(s)"; exit 0
fi
LOG_DIR="$WORK_ROOT/$OUT"
[ -n "${PAIREDRNG_OFT_SEED:-}" ] && LOG_DIR="$OUT"
CMD=(python -X faulthandler "$HERE/oft_eval_range.py" --pretrained_checkpoint "$CKPT" --task_suite_name "$SUITE"
  --model_family openvla ${EXTRA_OFT_ARGS:-} --num_trials_per_task "$TRIALS" --seed "$SEED"
  --local_log_dir "$LOG_DIR" --use_wandb False)
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY_RUN cd $OPENVLA_OFT_ROOT && FIRST=$FIRST LAST=$LAST CONDITION=$CONDITION LIBERO_TREE_PATH=$LIBERO_TREE_PATH CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID $(printf '%q ' "${CMD[@]}")>> $WORK_ROOT/$LOG"
  exit 0
fi
mkdir -p "$OUT" outputs/logs
cd "$OPENVLA_OFT_ROOT"
"${CMD[@]}" >> "$WORK_ROOT/$LOG" 2>> "$WORK_ROOT/${LOG%.log}.err"
status=$?
echo "OFTP_DONE $LABEL/$TREE/$SUITE/$CONDITION $FIRST..$LAST status=$status"
exit "$status"
