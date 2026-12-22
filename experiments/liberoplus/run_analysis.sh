#!/bin/bash
# From per-episode outputs to the paper's instruction-study estimates, in one pass.
#
#   bash run_analysis.sh --work-root "$WORK_ROOT" --out "$WORK_ROOT/analysis"
#       fold $WORK_ROOT/results/eval (LeRobot cells) and $WORK_ROOT/outputs/logs (OpenVLA-OFT process
#       logs) into $WORK_ROOT/results, then analyse
#   bash run_analysis.sh --tables-dir DIR --labels-dir DIR --out OUT
#       analyse existing tables (eval_table_libero_plus_<suite>.csv, labels_<suite>.csv)
#
# Steps: labels (fold/label_suite.py; needs LIBERO_PLUS_ROOT and the LIBERO-Plus venv, skipped when
# the four labels_<suite>.csv exist) -> per-suite outcome tables (fold/build_eval_table.py) -> OFT
# columns (fold/refold_oft_logs.py extract + fold --write, when OFT logs exist) -> repair census ->
# paired counts, effects and matrix macros (analysis/paired_counts.py) -> instance and base-task
# bootstrap intervals (analysis/build_instruction_intervals.py) -> ordering map
# (analysis/build_ordering_map.py) -> base-task cluster sensitivity (analysis/cluster_sensitivity.py)
# -> best-offset residuals with the scale and floor check (analysis/instruction_residuals.py) ->
# seeded replication and padded control reports (pairedrng/pairedrng_analyze.py,
# padded/padded_analyze.py) when their cells exist under results/eval/pairedrng.
# The bootstrap steps need every suite's table; PYTHON selects the interpreter (default python3;
# numpy is required by the interval step).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

WORK=""; TABLES=""; LABELS=""; OUT=""; SKIP_FOLD=0
while [ $# -gt 0 ]; do
  case "$1" in
    --work-root) WORK="$2"; shift 2 ;;
    --tables-dir) TABLES="$2"; shift 2 ;;
    --labels-dir) LABELS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --skip-fold) SKIP_FOLD=1; shift ;;
    -h|--help) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$WORK" ] || WORK="${WORK_ROOT:-}"
[ -n "$OUT" ] || { echo "set --out" >&2; exit 2; }
if [ -n "$TABLES" ]; then
  SKIP_FOLD=1
  [ -n "$LABELS" ] || LABELS="$TABLES"
else
  [ -n "$WORK" ] || { echo "set --work-root (or WORK_ROOT) or --tables-dir" >&2; exit 2; }
  TABLES="$WORK/results"; [ -n "$LABELS" ] || LABELS="$TABLES"
fi
mkdir -p "$OUT" "$TABLES"
SUITES="libero_object libero_spatial libero_goal libero_10"

if [ "$SKIP_FOLD" = 0 ]; then
  echo "== labels"
  need=0; for s in $SUITES; do [ -f "$LABELS/labels_$s.csv" ] || need=1; done
  if [ "$need" = 1 ]; then
    [ -n "${LIBERO_PLUS_ROOT:-}" ] || { echo "labels_<suite>.csv missing under $LABELS and LIBERO_PLUS_ROOT unset" >&2; exit 2; }
    "$PY" "$HERE/fold/label_suite.py" --out-dir "$LABELS"
  else
    echo "labels present under $LABELS"
  fi
  echo "== outcome tables"
  "$PY" "$HERE/fold/build_eval_table.py" --eval-root "$WORK/results/eval" --env libero_plus --out-dir "$TABLES"
  if ls "$WORK"/outputs/logs/oftp_*_plus_*.log >/dev/null 2>&1; then
    echo "== OpenVLA-OFT columns"
    "$PY" "$HERE/fold/refold_oft_logs.py" extract --root "$WORK" --out-dir "$TABLES/oft_logs"
    "$PY" "$HERE/fold/refold_oft_logs.py" fold --events-dir "$TABLES/oft_logs" --tables-dir "$TABLES" \
      --labels-dir "$LABELS" --out-dir "$OUT" --write | tee "$OUT/oft_fold.log"
  else
    echo "== no OpenVLA-OFT logs under $WORK/outputs/logs; OFT columns not folded"
  fi
fi

echo "== repair census"
"$PY" "$HERE/fold/repair_census.py" --labels-dir "$LABELS" | tee "$OUT/repair_census.txt"
echo "== paired counts"
"$PY" "$HERE/analysis/paired_counts.py" --tables-dir "$TABLES" --labels-dir "$LABELS" --out-dir "$OUT" | tee "$OUT/paired_counts.log"

complete=1; for s in $SUITES; do [ -f "$TABLES/eval_table_libero_plus_$s.csv" ] || complete=0; done
if [ "$complete" = 1 ]; then
  echo "== instance and base-task bootstrap intervals"
  "$PY" "$HERE/analysis/build_instruction_intervals.py" --tables-dir "$TABLES" --labels-dir "$LABELS" --out-dir "$OUT" | tee "$OUT/instruction_intervals.log"
  echo "== ordering map"
  "$PY" "$HERE/analysis/build_ordering_map.py" --tables-dir "$TABLES" --out "$OUT/ordering_map.json" | tee "$OUT/ordering_map.log"
  echo "== base-task cluster sensitivity"
  "$PY" "$HERE/analysis/cluster_sensitivity.py" --tables-dir "$TABLES" --labels-dir "$LABELS" --ordering-map "$OUT/ordering_map.json" --out-dir "$OUT" | tee "$OUT/cluster_sensitivity.log"
  echo "== best-offset residuals"
  "$PY" "$HERE/analysis/instruction_residuals.py" --effects "$OUT/instruction_effects.json" --out-dir "$OUT" | tee "$OUT/instruction_residuals.log"
else
  echo "== a suite's table is missing; the bootstrap, ordering-map, cluster and residual steps need all four suites"
fi

if [ -d "$TABLES/eval/pairedrng" ]; then
  IDS="${PAIREDRNG_IDS_DIR:-$TABLES}"
  echo "== seeded replication"
  "$PY" "$HERE/pairedrng/pairedrng_analyze.py" --results "$TABLES" --ids-dir "$IDS" --out "$OUT/pairedrng_analysis.md" > /dev/null \
    && echo "wrote $OUT/pairedrng_analysis.md" || echo "seeded replication: cells incomplete (see the message above)"
  echo "== length-matched control"
  "$PY" "$HERE/padded/padded_analyze.py" --results "$TABLES" --ids-dir "$IDS" --out "$OUT/padded_analysis.md" > /dev/null \
    && echo "wrote $OUT/padded_analysis.md" || echo "length-matched control: cells incomplete (see the message above)"
fi
echo "== done: estimates under $OUT"
