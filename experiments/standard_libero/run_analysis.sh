#!/bin/bash
# From a pinned standard-LIBERO run directory (or recorded episodes) to every estimate the paper
# reports for the execution-horizon sweep and the suffix test.
#
#   LIBERO_VANILLA_ROOT=... bash run_analysis.sh --out-dir OUT --root WORK_ROOT [--blocks "1 2 4"] [--exceptions FILE]
#   bash run_analysis.sh --out-dir OUT --episodes FILE [--episodes FILE ...]
#
# Steps (each writes into OUT):
#   1. episodes.jsonl              pinned_aggregate.py --root WORK_ROOT --format episodes, validating every
#                                  cell; or the given episodes files concatenated (.gz accepted)
#   2. endpoint_rates.json         success rate of every model x suite x horizon (blocks 1, 2, 4)
#      suffix_rates.json           success rate of every model x k on LIBERO-Object (block 3)
#   3. paired_default_vs_h10.json  paired 95% intervals, default horizon vs h=10
#      paired_default_vs_h5_h25.json                       default horizon vs h=5 and vs h=25
#      paired_k0_vs_k.json                                 k=0 vs k=2, 8, 32
#   4. horizon_endpoint_numbers.tex, horizon_reversals_paired.json
#                                  order changes between the default horizon and h=10 (needs the
#                                  default and h=10 arms of the six horizon-sweep models complete)
# Options: --blocks limits the cells read from WORK_ROOT (default "1 2 3 4"); --exceptions names
# the JSON list of recorded missing outcomes (see pinned_aggregate.py); PYTHON selects the
# interpreter (default python3; needs numpy).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

OUT=""; ROOT=""; BLOCKS="1 2 3 4"; EXCEPTIONS=""; EPISODES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --out-dir) OUT="$2"; shift 2 ;;
    --root) ROOT="$2"; shift 2 ;;
    --blocks) BLOCKS="$2"; shift 2 ;;
    --exceptions) EXCEPTIONS="$2"; shift 2 ;;
    --episodes) EPISODES+=("$2"); shift 2 ;;
    -h|--help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$OUT" ] || { echo "--out-dir is required" >&2; exit 2; }
sources=0
[ -n "$ROOT" ] && sources=$((sources + 1))
[ "${#EPISODES[@]}" -gt 0 ] && sources=$((sources + 1))
[ "$sources" -eq 1 ] || { echo "pass exactly one of --root and --episodes" >&2; exit 2; }
mkdir -p "$OUT"

if [ -n "$ROOT" ]; then
  : "${LIBERO_VANILLA_ROOT:?set LIBERO_VANILLA_ROOT: the aggregator checks the benchmark assets of every cell against it}"
  EXC=(); [ -n "$EXCEPTIONS" ] && EXC=(--exceptions "$EXCEPTIONS")
  status=0
  "$PYTHON" "$HERE/pinned_aggregate.py" --root "$ROOT" --blocks "$BLOCKS" "${EXC[@]+${EXC[@]}}" \
    --format episodes > "$OUT/episodes.jsonl" || status=$?
  if [ "$status" -ne 0 ]; then
    echo "run_analysis: some arms of blocks $BLOCKS are incomplete (listed above); the estimates below cover the complete arms only" >&2
  fi
else
  : > "$OUT/episodes.jsonl"
  for f in "${EPISODES[@]}"; do
    case "$f" in *.gz) gzip -dc "$f" >> "$OUT/episodes.jsonl" ;; *) cat "$f" >> "$OUT/episodes.jsonl" ;; esac
  done
fi
[ -s "$OUT/episodes.jsonl" ] || { echo "run_analysis: no complete arm; nothing to analyse" >&2; exit 1; }
echo "episodes: $(wc -l < "$OUT/episodes.jsonl" | tr -d ' ') in $OUT/episodes.jsonl"

"$PYTHON" "$HERE/pinned_aggregate.py" --episodes "$OUT/episodes.jsonl" --format e0 > "$OUT/endpoint_rates.json" 2>/dev/null
"$PYTHON" "$HERE/pinned_aggregate.py" --episodes "$OUT/episodes.jsonl" --format suffix > "$OUT/suffix_rates.json" 2>/dev/null
echo "rates: $OUT/endpoint_rates.json, $OUT/suffix_rates.json"

# Recorded missing outcomes (an arm with fewer than 500 episodes) are passed to the paired
# intervals, which then compare the units both arms have.
"$PYTHON" -c '
import json, re, sys
for r in json.load(open(sys.argv[1])):
    m = re.match(r"^(.*)_h(\d+)$", r["policy"])
    policy, arm = (m.group(1), "h" + m.group(2)) if m else (r["policy"], "default")
    for u in r.get("missing", []):
        print("%s/%s/%s/%d/%d" % (policy, r["suite"], arm, u["task"], u["state"]))
' "$OUT/endpoint_rates.json" > "$OUT/missing_units.txt"
MISSING=()
while IFS= read -r line; do [ -n "$line" ] && MISSING+=("$line"); done < "$OUT/missing_units.txt"
MISSING_ARGS=(); [ "${#MISSING[@]}" -gt 0 ] && MISSING_ARGS=(--missing "${MISSING[@]}")
"$PYTHON" "$HERE/analysis/paired_intervals.py" "$OUT/episodes.jsonl" --pairs default:h10 "${MISSING_ARGS[@]+${MISSING_ARGS[@]}}" > "$OUT/paired_default_vs_h10.json"
"$PYTHON" "$HERE/analysis/paired_intervals.py" "$OUT/episodes.jsonl" --pairs default:h5 default:h25 "${MISSING_ARGS[@]+${MISSING_ARGS[@]}}" > "$OUT/paired_default_vs_h5_h25.json"
"$PYTHON" "$HERE/analysis/paired_intervals.py" "$OUT/episodes.jsonl" --pairs k0:k2 k0:k8 k0:k32 "${MISSING_ARGS[@]+${MISSING_ARGS[@]}}" > "$OUT/paired_k0_vs_k.json"
echo "paired intervals: $OUT/paired_default_vs_h10.json, $OUT/paired_default_vs_h5_h25.json, $OUT/paired_k0_vs_k.json"

if "$PYTHON" -c '
import json, sys
rows = {(r["suite"], r["policy"]): r for r in json.load(open(sys.argv[1]))}
six = ("pi0", "pi05", "smolvla", "smolvla_plus", "evo1", "xvla")
suites = ("libero_object", "libero_spatial", "libero_goal", "libero_10")
complete = all("incomplete" not in rows[(s, p)] and "incomplete" not in rows[(s, p + "_h10")] for s in suites for p in six)
sys.exit(0 if complete else 1)
' "$OUT/endpoint_rates.json"; then
  "$PYTHON" "$HERE/analysis/build_horizon_endpoint_counts.py" "$OUT/episodes.jsonl" --out-dir "$OUT"
  echo "endpoint order changes: $OUT/horizon_endpoint_numbers.tex, $OUT/horizon_reversals_paired.json"
else
  echo "endpoint order changes skipped: the default and h=10 arms of the six horizon-sweep models are not all complete"
fi
