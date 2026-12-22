#!/bin/bash
# From a LIBERO-Goal instruction-swap run directory (or its recorded aggregate) to the paper's
# Goal estimates.
#
#   bash run_analysis.sh --out-dir OUT --root WORK_ROOT [--calibration FILE] [--allow-partial]
#   bash run_analysis.sh --out-dir OUT --aggregate FILE [--calibration FILE] [--allow-partial]
#   bash run_analysis.sh --out-dir OUT --episodes FILE
#
# Steps (each writes into OUT):
#   1. goal_aggregate.json        aggregate_goal_instruction.py --root WORK_ROOT, validating every cell
#                                 (or the given --aggregate file)
#   2. goal_instruction.json      build_goal_instruction.py --import: the validated per-episode record
#   3. goal_instruction_analysis.json, goal_instruction.tex, goal_instruction_numbers.tex
#                                 build_goal_instruction.py: rates with Wilson intervals, paired
#                                 task-stratified bootstrap contrasts, redirection statistics (G, S, F, D)
#                                 and the A/B categories of every model
# --episodes starts at step 3 from an existing record (plain or .gz). --calibration adds each
# model's standard-LIBERO Goal rate at its default horizon (the endpoint_rates.json of
# ../standard_libero/run_analysis.sh) as calibration_pct. --allow-partial imports when arms are
# missing; it is added automatically when the aggregator reports incomplete arms. PYTHON selects
# the interpreter (default python3; needs numpy).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

OUT=""; ROOT=""; AGGREGATE=""; EPISODES=""; CALIBRATION=""; PARTIAL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --out-dir) OUT="$2"; shift 2 ;;
    --root) ROOT="$2"; shift 2 ;;
    --aggregate) AGGREGATE="$2"; shift 2 ;;
    --episodes) EPISODES="$2"; shift 2 ;;
    --calibration) CALIBRATION="$2"; shift 2 ;;
    --allow-partial) PARTIAL=1; shift ;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$OUT" ] || { echo "--out-dir is required" >&2; exit 2; }
count=0; for v in "$ROOT" "$AGGREGATE" "$EPISODES"; do [ -n "$v" ] && count=$((count + 1)); done
[ "$count" -eq 1 ] || { echo "pass exactly one of --root, --aggregate and --episodes" >&2; exit 2; }
mkdir -p "$OUT"

if [ -z "$EPISODES" ]; then
  if [ -n "$ROOT" ]; then
    status=0
    "$PYTHON" "$HERE/aggregate_goal_instruction.py" --root "$ROOT" > "$OUT/goal_aggregate.json" || status=$?
    if [ "$status" -ne 0 ]; then
      echo "run_analysis: some arms are incomplete (listed above); importing the complete arms only" >&2
      PARTIAL=1
    fi
    AGGREGATE="$OUT/goal_aggregate.json"
  fi
  CAL=(); [ -n "$CALIBRATION" ] && CAL=(--calibration "$CALIBRATION")
  PART=(); [ -n "$PARTIAL" ] && PART=(--allow-partial)
  "$PYTHON" "$HERE/build_goal_instruction.py" --import "$AGGREGATE" --out-dir "$OUT" \
    "${CAL[@]+${CAL[@]}}" "${PART[@]+${PART[@]}}"
  EPISODES="$OUT/goal_instruction.json"
fi
"$PYTHON" "$HERE/build_goal_instruction.py" --episodes "$EPISODES" --out-dir "$OUT"
echo "wrote $OUT/goal_instruction_analysis.json, $OUT/goal_instruction.tex, $OUT/goal_instruction_numbers.tex"
