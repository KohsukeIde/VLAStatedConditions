#!/bin/bash
# An OFT-family checkpoint over a whole LIBERO-Plus suite, both instruction conditions, in chunks of
# 16 instances (the chunk size the matrix used for this route), spread over the visible GPUs. Chunks
# whose outcomes are complete are skipped, so the script can be rerun until the suite is done.
#
#   WORK_ROOT=... LIBERO_PLUS_ROOT=... OPENVLA_OFT_ROOT=... \
#   bash run_oft_plus_matrix.sh <LABEL> <SUITE> [CHUNK]
#
# LABEL: oft or oftplus_sii (see run_oft_plus.sh, which also resolves the checkpoint directory; set
# CKPT to override). Environment: CONDS (default "shipped repaired"), NUM_GPUS, DRY_RUN=1.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/../eval/gpu_slots.sh"
WORK_ROOT="${WORK_ROOT:?set WORK_ROOT to a writable run directory}"
LABEL="${1:?usage: run_oft_plus_matrix.sh <LABEL> <SUITE> [CHUNK]}"; SUITE="${2:?usage: run_oft_plus_matrix.sh <LABEL> <SUITE> [CHUNK]}"; CHUNK="${3:-16}"
CONDS="${CONDS:-shipped repaired}"; TRIALS="${TRIALS:-1}"
case "$SUITE" in libero_object) POP=2518;; libero_spatial) POP=2402;; libero_goal) POP=2591;; libero_10) POP=2519;; *) echo "unknown suite $SUITE" >&2; exit 2;; esac

CELLS=$(mktemp "${TMPDIR:-/tmp}/oft_cells.XXXXXX")
trap 'rm -f "$CELLS"' EXIT
for cond in $CONDS; do
  for (( f=0; f<POP; f+=CHUNK )); do
    l=$(( f + CHUNK - 1 )); (( l >= POP )) && l=$(( POP - 1 ))
    d="$WORK_ROOT/results/eval_oft/plus/$SUITE/$LABEL/$cond/chunk_${f}_${l}"
    have=$(cat "$d"/EVAL-*.txt 2>/dev/null | grep -c '^Success:' || true)
    [ "${have:-0}" -ge $(( (l - f + 1) * TRIALS )) ] && continue
    printf 'LABEL=%q SUITE=%q LIBERO_TREE=plus CONDITION=%q FIRST=%q LAST=%q TRIALS=%q %sbash %q\n' \
      "$LABEL" "$SUITE" "$cond" "$f" "$l" "$TRIALS" "${CKPT:+CKPT=$(printf %q "$CKPT") }" "$HERE/run_oft_plus.sh" >> "$CELLS"
  done
done
run_cells "$CELLS"
