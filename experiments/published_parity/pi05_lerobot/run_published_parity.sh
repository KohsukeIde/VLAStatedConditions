#!/bin/bash
# pi0.5 on LeRobot's own LIBERO evaluation loop at ten executed actions, for the comparison with
# the published LeRobot results (Appendix D). This loop skips an initial state after each success,
# so the evaluated states depend on the outcomes, and it runs all ten tasks of a suite in one
# process. Every other standard-LIBERO evaluation uses the fixed-order loop of
# ../../standard_libero/run_pinned.py.
#
#   WORK_ROOT=... LIBERO_VANILLA_ROOT=... bash run_published_parity.sh
#   python3 summarize_parity.py --root "$WORK_ROOT" > parity.json
#
# The values reported in Appendix D were recorded with LeRobot 0.5.2, the version the appendix names.
# Environment: the LeRobot 0.6.0 venv of setup/liberoplus_env/setup_env.sh, activated; the pi0.5
# checkpoint at $WORK_ROOT/ckpts/pi05 (setup/checkpoints/fetch_checkpoints.sh).
# Variables:
#   WORK_ROOT             writable run directory (required); receives results/ and outputs/logs/
#   LIBERO_VANILLA_ROOT   the LIBERO checkout (required; see ../../standard_libero/run_libero_eval.sh)
#   LIBEROPLUS_EVAL       directory holding _default_eval.py and the rename/readbuf shims
#                         (default ../../liberoplus/eval)
#   HORIZON               executed actions (default 10, the value of the parity check)
#   SUITES                suites to run (default "libero_spatial libero_object libero_goal libero_10")
#   CUDA_VISIBLE_DEVICES, MUJOCO_EGL_DEVICE_ID   the GPU (default 0); the four suites run one after another
#   HF_HOME, HF_HUB_OFFLINE, LIBERO_CONFIG_PATH, PYTHON   passed to run_libero_eval.sh unchanged
#   DRY_RUN=1             print each suite's evaluation command without running it
# Output: results/eval/libero/<suite>/pi05_h<HORIZON>/shipped/chunk_0_9/eval_info.json under
# WORK_ROOT (50 episodes x 10 tasks per suite). A suite whose eval_info.json exists is skipped.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROUTE="$HERE/../../standard_libero/run_libero_eval.sh"
LIBEROPLUS_EVAL="${LIBEROPLUS_EVAL:-$HERE/../../liberoplus/eval}"
: "${WORK_ROOT:?set WORK_ROOT to a writable run directory}"
: "${LIBERO_VANILLA_ROOT:?set LIBERO_VANILLA_ROOT to a vanilla LIBERO checkout}"
HORIZON="${HORIZON:-10}"
SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"

for SUITE in $SUITES; do
  OUT="$WORK_ROOT/results/eval/libero/$SUITE/pi05_h${HORIZON}/shipped/chunk_0_9"
  if [ -f "$OUT/eval_info.json" ] && [ "${DRY_RUN:-0}" != 1 ]; then
    echo "skip $SUITE: $OUT/eval_info.json exists"
    continue
  fi
  POLICY=pi05 POLICY_PATH=ckpts/pi05 SUITE="$SUITE" FIRST=0 LAST=9 EPISODES=50 SEED=0 \
    HORIZON="$HORIZON" ARM=shipped EVAL_SCRIPT="$LIBEROPLUS_EVAL/_default_eval.py" \
    LIBEROPLUS_SHIMS="$LIBEROPLUS_EVAL" bash "$ROUTE"
done
