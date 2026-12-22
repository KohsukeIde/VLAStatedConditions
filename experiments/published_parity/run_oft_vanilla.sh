#!/bin/bash
# OpenVLA-OFT through its OWN published evaluation script, on vanilla LIBERO (published-route
# reproduction, Appendix D). Uses experiments/robot/libero/run_libero_eval.py from the openvla-oft
# checkout unmodified: no LIBERO-Plus wrapper, no instruction repair. 50 trials per task (500
# episodes per suite, the evaluator's default), seed 7.
#
#   WORK_ROOT=... LIBERO_VANILLA_ROOT=... OPENVLA_OFT_ROOT=... SUITE=libero_object bash run_oft_vanilla.sh
#
# CKPT is the checkpoint directory, default ckpts/openvla_oft_libero_<suite> under WORK_ROOT (written
# by setup/checkpoints/fetch_checkpoints.sh). Activate the OFT venv
# (setup/liberoplus_env/setup_oft_env.sh) first. Output: $WORK_ROOT/results/eval_oft/vanilla/<SUITE>/oft/
# and $WORK_ROOT/outputs/logs/oft_oft_vanilla_<SUITE>.log. DRY_RUN=1 prints the command.
set -uo pipefail
WORK_ROOT="${WORK_ROOT:?set WORK_ROOT to a writable run directory}"
LIBERO_VANILLA_ROOT="${LIBERO_VANILLA_ROOT:?set LIBERO_VANILLA_ROOT to the upstream LIBERO checkout}"
OPENVLA_OFT_ROOT="${OPENVLA_OFT_ROOT:?set OPENVLA_OFT_ROOT to the openvla-oft checkout}"
cd "$WORK_ROOT"

# Optional stability setting for the off-screen renderer (see experiments/liberoplus/eval/run_eval.sh).
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-33554432}" MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-1073741824}" MALLOC_TOP_PAD_="${MALLOC_TOP_PAD_:-268435456}"

SUITE="${SUITE:?}"; TRIALS="${TRIALS:-50}"; SEED="${SEED:-7}"
FAMILY="${MODEL_FAMILY:-openvla}"; LABEL="${LABEL:-oft}"
CKPT="${CKPT:-ckpts/openvla_oft_libero_${SUITE#libero_}}"
case "$CKPT" in /*) ;; *) CKPT="$WORK_ROOT/$CKPT" ;; esac
[ -d "$CKPT" ] || { echo "checkpoint directory $CKPT not found (see setup/checkpoints/fetch_checkpoints.sh)" >&2; exit 2; }
export PYTHONPATH="$LIBERO_VANILLA_ROOT:$OPENVLA_OFT_ROOT:${PYTHONPATH:-}" LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$LIBERO_VANILLA_ROOT/.libero_config}"
export TORCHDYNAMO_DISABLE=1 MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-${CUDA_VISIBLE_DEVICES%%,*}}"
export PYTHONUNBUFFERED=1 ROBOSUITE_LOG_FILE=/dev/null PYTHONFAULTHANDLER=1

OUT="results/eval_oft/vanilla/$SUITE/$LABEL"; LOG="outputs/logs/oft_${LABEL}_vanilla_${SUITE}.log"
CMD=(python -X faulthandler experiments/robot/libero/run_libero_eval.py --pretrained_checkpoint "$CKPT" --task_suite_name "$SUITE"
  --model_family "$FAMILY" ${EXTRA_OFT_ARGS:-} --num_trials_per_task "$TRIALS" --seed "$SEED" --local_log_dir "$WORK_ROOT/$OUT"
  --use_wandb False)
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY_RUN cd $OPENVLA_OFT_ROOT && $(printf '%q ' "${CMD[@]}")> $WORK_ROOT/$LOG"
  exit 0
fi
mkdir -p "$OUT" outputs/logs
cd "$OPENVLA_OFT_ROOT"
"${CMD[@]}" > "$WORK_ROOT/$LOG" 2> "$WORK_ROOT/${LOG%.log}.err"
status=$?; echo "OFT_DONE vanilla/$SUITE status=$status"; tail -2 "$WORK_ROOT/$LOG" | cut -c1-140; exit "$status"
