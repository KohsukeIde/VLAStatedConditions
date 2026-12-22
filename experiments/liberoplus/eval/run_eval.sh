#!/bin/bash
# One evaluation cell: a policy, a suite, an instance range, an instruction condition.
#
#   WORK_ROOT=... LIBERO_PLUS_ROOT=... \
#   POLICY=pi0 POLICY_PATH=ckpts/pi0 BACKBONE=pi0 \
#   SUITE=libero_object ENV_TYPE=libero_plus CONDITION=shipped \
#   FIRST=0 LAST=63 bash run_eval.sh
#
# Activate the venv from setup/liberoplus_env/setup_env.sh first. POLICY_PATH is a checkpoint
# directory (relative paths resolve against WORK_ROOT; setup/checkpoints/fetch_checkpoints.sh writes
# ckpts/<label>) or a Hugging Face model id. Model files that are not in the checkpoint directory
# (tokenizers, vision backbones) come from the Hugging Face hub on first use, into the standard
# cache (HF_HOME); set HF_HUB_OFFLINE=1 yourself once the cache is complete.
# Output: $WORK_ROOT/results/eval/<ENV_TYPE>/<SUITE>/<POLICY>[_h<HORIZON>]/<CONDITION>/chunk_<FIRST>_<LAST>/
# A cell whose eval_info.json exists is skipped (FORCE=1 reruns it). DRY_RUN=1 prints the command.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WORK_ROOT="${WORK_ROOT:?set WORK_ROOT to a writable run directory}"
LIBERO_PLUS_ROOT="${LIBERO_PLUS_ROOT:?set LIBERO_PLUS_ROOT to the LIBERO-Plus checkout (see setup/liberoplus_env)}"
cd "$WORK_ROOT"

# Optional stability settings for the off-screen renderer. They do not change what an episode does.
# Keep freed host memory mapped: some NVIDIA EGL drivers key pinned transfer pages by address and
# abort on the next pixel read once glibc has unmapped and re-mapped them.
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-33554432}" MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-1073741824}" MALLOC_TOP_PAD_="${MALLOC_TOP_PAD_:-268435456}"
# Collect stale objects right after each reset instead of mid-rollout (eval/_gc_at_reset.py);
# LEROBOT_REUSE_READBUF=1 additionally keeps one pixel readback buffer per render context
# (eval/_reuse_readbuf.py). Both are hooks the entry points import; they are inert unless enabled.
export LEROBOT_GC_AT_RESET="${LEROBOT_GC_AT_RESET:-1}"

export PYTHONPATH="$LIBERO_PLUS_ROOT:${PYTHONPATH:-}" LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$LIBERO_PLUS_ROOT/.libero_config}"
export TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_DISABLE=1 MUJOCO_GL=egl
# Slot i uses GPU i: the matrix launcher sets both for each worker; a single cell uses GPU 0.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-${CUDA_VISIBLE_DEVICES%%,*}}"
export PYTHONUNBUFFERED=1 ROBOSUITE_LOG_FILE=/dev/null PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
export LIBERO_PLUS_LANGUAGE_INSTRUCTIONS="${LIBERO_PLUS_LANGUAGE_INSTRUCTIONS:-$HERE/language_instructions.txt}"
export LIBERO_PLUS_RENAME_MAPS="${LIBERO_PLUS_RENAME_MAPS:-$HERE/rename_maps.json}"
export PYTHONPATH="$HERE:$PYTHONPATH"

POLICY="${POLICY:?}"; POLICY_PATH="${POLICY_PATH:?}"; SUITE="${SUITE:?}"
ENV_TYPE="${ENV_TYPE:-libero_plus}"; CONDITION="${CONDITION:-shipped}"
FIRST="${FIRST:?}"; LAST="${LAST:?}"; EPISODES="${EPISODES:-1}"; SEED="${SEED:-0}"; HORIZON="${HORIZON:-}"
BACKBONE="${BACKBONE:-}"
# A checkpoint directory is passed as an absolute path; anything else goes to LeRobot as given.
if [ -d "$POLICY_PATH" ]; then POLICY_PATH="$(cd "$POLICY_PATH" && pwd)"; fi
RENAME_ARGS=()
# Camera-key map: either the roster's map for a known backbone, or an explicit JSON for a policy
# the roster does not carry one for (passed whole, never word-split).
if [ -n "${RENAME_MAP_JSON:-}" ]; then
  RENAME_ARGS=(--rename_map="$RENAME_MAP_JSON")
elif [ -n "$BACKBONE" ]; then
  RENAME_MAP=$(python3 "$HERE/rename_map.py" "$BACKBONE")
  [ -n "$RENAME_MAP" ] && RENAME_ARGS=(--rename_map="$RENAME_MAP")
fi
# X-VLA predicts absolute end-effector targets; LeRobot's LIBERO wrapper defaults to relative
# control, which would silently misread every action. The published X-VLA route sets this flag.
case "$POLICY" in xvla*)
  EXTRA_ARGS="${EXTRA_ARGS:-} --env.control_mode=absolute" ;;
esac
case "$CONDITION" in
  shipped)  ENTRY="$HERE/_default_eval.py" ;;
  repaired) ENTRY="$HERE/eval_clean_instruction.py" ;;
  padded)   ENTRY="$HERE/eval_padded_instruction.py" ;;
  *) echo "unknown CONDITION $CONDITION"; exit 2 ;;
esac
HSUF=""; [ -n "$HORIZON" ] && { HSUF="_h${HORIZON}"; EXTRA_ARGS="${EXTRA_ARGS:-} --policy.n_action_steps=$HORIZON"; }
OUT="results/eval/${OUT_ROOT:-$ENV_TYPE}/$SUITE/$POLICY${HSUF}${OUT_SUFFIX:-}/$CONDITION/chunk_${CHUNK_TAG:-${FIRST}_${LAST}}"
LOG="outputs/logs/eval_${OUT_ROOT:-$ENV_TYPE}_${SUITE}_${POLICY}${HSUF}${OUT_SUFFIX:-}_${CONDITION}_${CHUNK_TAG:-${FIRST}_${LAST}}.log"
if [ -f "$OUT/eval_info.json" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "EVAL_SKIP $OUT/eval_info.json exists"; exit 0
fi
IDS=${IDS_JSON:-$(python3 -c "print('[' + ','.join(str(i) for i in range($FIRST, $LAST + 1)) + ']')")}
CMD=(python3 "$ENTRY"
  --policy.path="$POLICY_PATH" --policy.device=cuda
  --env.type="$ENV_TYPE" --env.task="$SUITE" --env.task_ids="$IDS"
  --eval.n_episodes="$EPISODES" --eval.batch_size=1 --seed="$SEED"
  "${RENAME_ARGS[@]+${RENAME_ARGS[@]}}"
  ${EXTRA_ARGS:-}
  --output_dir="$OUT")
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY_RUN cd $WORK_ROOT && CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID ${LEROBOT_INSTANCE_SEED:+LEROBOT_INSTANCE_SEED=$LEROBOT_INSTANCE_SEED }$(printf '%q ' "${CMD[@]}")"
  exit 0
fi
mkdir -p "$(dirname "$OUT")" outputs/logs
echo "EVAL_START $ENV_TYPE/$SUITE/$POLICY$HSUF/$CONDITION $FIRST..$LAST"
stdbuf -oL "${CMD[@]}" | tee "$LOG"
status=${PIPESTATUS[0]}
echo "EVAL_DONE $ENV_TYPE/$SUITE/$POLICY$HSUF/$CONDITION $FIRST..$LAST status=$status info=$([ -f "$OUT/eval_info.json" ] && echo yes || echo no)"
exit "$status"
