#!/bin/bash
# The LIBERO-Plus instruction matrix: every policy in policies.txt, over every suite, both
# instruction conditions (original = shipped, repaired), in chunks of 64 instances, spread over the
# visible GPUs (eval/gpu_slots.sh). Cells whose eval_info.json exists are skipped, so the script can
# be rerun until every cell is complete.
#
#   WORK_ROOT=... LIBERO_PLUS_ROOT=... bash run_matrix.sh [ONLY_POLICY] [HORIZON]
#
# ONLY_POLICY restricts the run to one label ("" or "all" = every label). HORIZON, when given, adds
# --policy.n_action_steps and tags the output with _h<HORIZON>; the paper's matrix ran the default
# horizon for all eight policies and HORIZON=10 for pi0, pi05, smolvla and smolvla_plus.
# Environment: SUITES, CONDS, CHUNK (default 64), NUM_GPUS (default: visible GPUs), DRY_RUN=1
# (print the cells). Checkpoints: the roster's second column, relative to WORK_ROOT.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$HERE/../eval"
# shellcheck disable=SC1091
source "$EVAL_DIR/gpu_slots.sh"
WORK_ROOT="${WORK_ROOT:?set WORK_ROOT to a writable run directory}"
LIBERO_PLUS_ROOT="${LIBERO_PLUS_ROOT:?set LIBERO_PLUS_ROOT to the LIBERO-Plus checkout}"
ONLY="${1:-}"; [ "$ONLY" = all ] && ONLY=""
HORIZON="${2:-}"
SUITES="${SUITES:-libero_object libero_spatial libero_goal libero_10}"
CONDS="${CONDS:-shipped repaired}"
CHUNK="${CHUNK:-64}"
ROSTER="${ROSTER:-$HERE/policies.txt}"

# Instances per suite at the pinned LIBERO-Plus asset revision (see setup/liberoplus_env).
population() {
  case "$1" in
    libero_object) echo 2518 ;; libero_spatial) echo 2402 ;; libero_goal) echo 2591 ;; libero_10) echo 2519 ;;
    *) echo "unknown suite $1" >&2; return 1 ;;
  esac
}

CELLS=$(mktemp "${TMPDIR:-/tmp}/liberoplus_cells.XXXXXX")
trap 'rm -f "$CELLS"' EXIT
hsuf=""; [ -n "$HORIZON" ] && hsuf="_h${HORIZON}"
while read -r label ckpt backbone map; do
  [ -z "$label" ] && continue; case "$label" in \#*) continue;; esac
  [ -n "$ONLY" ] && [ "$label" != "$ONLY" ] && continue
  case "$ckpt" in /*) ckpt_path="$ckpt" ;; *) ckpt_path="$WORK_ROOT/$ckpt" ;; esac
  for suite in $SUITES; do
    POP=$(population "$suite") || exit 2
    for cond in $CONDS; do
      for (( f=0; f<POP; f+=CHUNK )); do
        l=$(( f + CHUNK - 1 )); (( l >= POP )) && l=$(( POP - 1 ))
        out="$WORK_ROOT/results/eval/libero_plus/$suite/${label}${hsuf}/$cond/chunk_${f}_${l}/eval_info.json"
        [ -f "$out" ] && continue
        printf 'WORK_ROOT=%q LIBERO_PLUS_ROOT=%q POLICY=%q POLICY_PATH=%q BACKBONE=%q RENAME_MAP_JSON=%q SUITE=%q ENV_TYPE=libero_plus CONDITION=%q FIRST=%q LAST=%q EPISODES=1 HORIZON=%q bash %q\n' \
          "$WORK_ROOT" "$LIBERO_PLUS_ROOT" "$label" "$ckpt_path" "${backbone/#-/}" "${map:-}" "$suite" "$cond" "$f" "$l" "$HORIZON" "$EVAL_DIR/run_eval.sh" >> "$CELLS"
      done
    done
  done
done < "$ROSTER"
run_cells "$CELLS"
