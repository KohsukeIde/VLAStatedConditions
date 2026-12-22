#!/bin/bash
# One evaluation cell on vanilla (published) LIBERO: a policy, a suite, one task, one arm.
#
#   WORK_ROOT=... LIBERO_VANILLA_ROOT=... \
#   POLICY=pi05 POLICY_PATH=ckpts/pi05 SUITE=libero_object FIRST=0 LAST=0 \
#   EPISODES=50 SEED=0 ARM=pinned EVAL_SCRIPT=eval_pinned.py \
#   bash run_libero_eval.sh
#
# Every standard-LIBERO evaluation in the paper runs through this script. Run it inside the
# LeRobot 0.6.0 environment built by setup/liberoplus_env/setup_env.sh (activate the venv first).
#
# Required:
#   WORK_ROOT            writable run directory; holds ckpts/<policy> and receives results/ and outputs/
#   LIBERO_VANILLA_ROOT  a checkout of https://github.com/Lifelong-Robot-Learning/LIBERO (the
#                        package directory is <root>/libero/libero); setup_env.sh prints it
#   POLICY, POLICY_PATH, SUITE, FIRST, LAST, EVAL_SCRIPT (a path, or a file next to this script)
# Optional:
#   EPISODES (1), SEED (0), HORIZON (empty = the checkpoint default), ARM (shipped), BACKBONE,
#   RENAME_MAP_JSON, EXTRA_ARGS
#   LIBEROPLUS_SHIMS     directory holding _reuse_readbuf.py, _gc_at_reset.py and rename_map.py
#                        (default ../liberoplus/eval)
#   LIBERO_CONFIG_PATH   LIBERO reads <LIBERO_CONFIG_PATH>/config.yaml for its asset paths. When
#                        unset, this script writes $WORK_ROOT/libero_config/config.yaml from
#                        LIBERO_VANILLA_ROOT on every run (LIBERO would otherwise prompt on stdin).
#   CUDA_VISIBLE_DEVICES, MUJOCO_EGL_DEVICE_ID   the GPU (default 0 for both)
#   HF_HOME, HF_HUB_OFFLINE   passed through unchanged; nothing is forced offline
#   PYTHON               interpreter (default python3)
#   DRY_RUN=1            print the resolved evaluation command and exit without running it
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

WORK_ROOT="${WORK_ROOT:?set WORK_ROOT to a writable run directory}"
LIBERO_VANILLA_ROOT="${LIBERO_VANILLA_ROOT:?set LIBERO_VANILLA_ROOT to a vanilla LIBERO checkout}"
LIBEROPLUS_SHIMS="${LIBEROPLUS_SHIMS:-$HERE/../liberoplus/eval}"
cd "$WORK_ROOT"

# Keep freed host memory mapped: on some NVIDIA EGL drivers, pinned transfer pages are keyed by
# address and the driver aborts on the next pixel read once glibc has unmapped and re-mapped them.
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-33554432}" MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-1073741824}" MALLOC_TOP_PAD_="${MALLOC_TOP_PAD_:-268435456}"
export PYTHONPATH="$LIBERO_VANILLA_ROOT:$LIBEROPLUS_SHIMS:$HERE:${PYTHONPATH:-}"
export TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_DISABLE=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1 ROBOSUITE_LOG_FILE=/dev/null PYTHONDONTWRITEBYTECODE=1
export LIBERO_VANILLA_ROOT

POLICY="${POLICY:?}"; POLICY_PATH="${POLICY_PATH:?}"; SUITE="${SUITE:?}"; FIRST="${FIRST:?}"; LAST="${LAST:?}"
EPISODES="${EPISODES:-1}"; SEED="${SEED:-0}"; BACKBONE="${BACKBONE:-}"; HORIZON="${HORIZON:-}"
ARM="${ARM:-shipped}"; EVAL_SCRIPT="${EVAL_SCRIPT:?set EVAL_SCRIPT (a path, or a file next to this script)}"
[ -f "$EVAL_SCRIPT" ] || EVAL_SCRIPT="$HERE/$EVAL_SCRIPT"

# X-VLA predicts absolute end-effector targets; LeRobot's LIBERO wrapper defaults to relative
# control, which would silently misread every action.
case "$POLICY" in xvla*) EXTRA_ARGS="${EXTRA_ARGS:-} --env.control_mode=absolute" ;; esac
HSUF=""; [ -n "$HORIZON" ] && { HSUF="_h${HORIZON}"; EXTRA_ARGS="${EXTRA_ARGS:-} --policy.n_action_steps=$HORIZON"; }
RENAME_ARGS=()
if [ -n "${RENAME_MAP_JSON:-}" ]; then
  RENAME_ARGS=(--rename_map="$RENAME_MAP_JSON")
elif [ -n "$BACKBONE" ]; then
  RENAME_MAP=$("$PYTHON" "$LIBEROPLUS_SHIMS/rename_map.py" "$BACKBONE")
  [ -n "$RENAME_MAP" ] && RENAME_ARGS=(--rename_map="$RENAME_MAP")
fi

OUT="results/eval/libero/$SUITE/$POLICY${HSUF}/$ARM/chunk_${FIRST}_${LAST}"
LOG="outputs/logs/eval_libero_${SUITE}_${POLICY}${HSUF}_${ARM}_${FIRST}_${LAST}.log"
IDS=$("$PYTHON" -c "print(\"[\" + \",\".join(str(i) for i in range($FIRST, $LAST + 1)) + \"]\")")
CMD=("$PYTHON" "$EVAL_SCRIPT" --policy.path="$POLICY_PATH" --policy.device=cuda
     --env.type=libero --env.task="$SUITE" --env.task_ids="$IDS" --eval.n_episodes="$EPISODES" --eval.batch_size=1 --seed="$SEED"
     "${RENAME_ARGS[@]+${RENAME_ARGS[@]}}" ${EXTRA_ARGS:-} --output_dir="$OUT")
if [ "${DRY_RUN:-0}" = 1 ]; then
  printf 'DRY_RUN cd %q &&' "$WORK_ROOT"
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

# LIBERO's paths come from a YAML file it would otherwise create interactively on first import.
if [ -z "${LIBERO_CONFIG_PATH:-}" ]; then
  export LIBERO_CONFIG_PATH="$WORK_ROOT/libero_config"
  mkdir -p "$LIBERO_CONFIG_PATH"
  PKG="$LIBERO_VANILLA_ROOT/libero/libero"
  TMP_CONFIG="$LIBERO_CONFIG_PATH/config.yaml.tmp.$$"
  printf 'assets: "%s"\nbddl_files: "%s"\nbenchmark_root: "%s"\ndatasets: "%s"\ninit_states: "%s"\n' \
    "$PKG/assets" "$PKG/bddl_files" "$PKG" "$LIBERO_VANILLA_ROOT/libero/datasets" "$PKG/init_files" > "$TMP_CONFIG"
  mv -f "$TMP_CONFIG" "$LIBERO_CONFIG_PATH/config.yaml"
else
  export LIBERO_CONFIG_PATH
  [ -f "$LIBERO_CONFIG_PATH/config.yaml" ] || { echo "LIBERO_CONFIG_PATH is set but $LIBERO_CONFIG_PATH/config.yaml does not exist" >&2; exit 2; }
fi

mkdir -p "$(dirname "$OUT")" outputs/logs
echo "EVAL_START libero/$SUITE/$POLICY $FIRST..$LAST arm=$ARM"
stdbuf -oL "${CMD[@]}" | tee "$LOG"
status=${PIPESTATUS[0]}
echo "EVAL_DONE libero/$SUITE/$POLICY $FIRST..$LAST status=$status"
exit "$status"
