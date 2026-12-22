#!/usr/bin/env bash
# Runs the fixed-order state-study and adaptation evaluations listed in a worklist
# (experiments/states/worklist). Items run one per GPU, GPUS_PER_NODE at a time, with worker
# starts staggered by STAGGER_SECONDS; each batch is first checked with --validate-only.
# Cells whose validated output already exists are skipped, so the script can be rerun.
#
#   PIN_CERT_ROOT=/path/to/work bash run_pin_cert.sh worklist.jsonl
#
# GPUS_PER_NODE defaults to the number of visible NVIDIA devices; GPU_IDS (space separated)
# names the device indices to use, default 0..GPUS_PER_NODE-1; slot i runs on the i-th of them.
# DRY_RUN=1 prints every cell and its evaluator command without running a simulator.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${PIN_CERT_ROOT:?Set PIN_CERT_ROOT to the evaluation working directory}"
WORKLIST="${1:?Usage: run_pin_cert.sh WORKLIST.jsonl}"
STAGGER_SECONDS="${STAGGER_SECONDS:-20}"
PYTHON="${PYTHON:-python3}"
DRY_RUN="${DRY_RUN:-0}"

if [ -z "${GPUS_PER_NODE:-}" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPUS_PER_NODE="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)"
  fi
  GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
  [ "$GPUS_PER_NODE" -ge 1 ] || GPUS_PER_NODE=1
fi
if [ -z "${GPU_IDS:-}" ]; then
  GPU_IDS="$(seq -s ' ' 0 $((GPUS_PER_NODE - 1)))"
fi
read -r -a gpu_ids <<< "$GPU_IDS"
GPUS_PER_NODE="${#gpu_ids[@]}"

export TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_DISABLE=1 MUJOCO_GL=egl
export PYTHONUNBUFFERED=1 ROBOSUITE_LOG_FILE=/dev/null

total=$(wc -l < "$WORKLIST" | tr -d ' ')
offset=0
overall_status=0

while [ "$offset" -lt "$total" ]; do
  chunk_file="$(mktemp "${TMPDIR:-/tmp}/pin_cert_chunk.XXXXXX")"
  PIN_CERT_OFFSET="$offset" PIN_CERT_GPU_IDS="$GPU_IDS" "$PYTHON" - "$WORKLIST" > "$chunk_file" <<'PY'
import json, os, sys

worklist = sys.argv[1]
offset = int(os.environ["PIN_CERT_OFFSET"])
gpus = [int(g) for g in os.environ["PIN_CERT_GPU_IDS"].split()]
with open(worklist) as handle:
    lines = [line for line in handle.read().splitlines() if line.strip()]
for gpu, line in zip(gpus, lines[offset:offset + len(gpus)]):
    item = json.loads(line)
    item["_pc_gpu"] = gpu
    print(json.dumps(item))
PY
  n=$(wc -l < "$chunk_file" | tr -d ' ')
  if [ "$n" -eq 0 ]; then
    rm -f "$chunk_file"
    break
  fi

  "$PYTHON" "$HERE/pin_cert_runner.py" --root "$ROOT" --chunk "$chunk_file" --gpu "${gpu_ids[0]}" --validate-only

  if [ "$DRY_RUN" != "0" ]; then
    for ((g = 0; g < n; g++)); do
      "$PYTHON" "$HERE/pin_cert_runner.py" --root "$ROOT" --chunk "$chunk_file" --gpu "${gpu_ids[$g]}" --dry-run
    done
  else
    pids=()
    for ((g = 0; g < n; g++)); do
      (
        sleep "$((g * STAGGER_SECONDS))"
        exec "$PYTHON" "$HERE/pin_cert_runner.py" --root "$ROOT" --chunk "$chunk_file" --gpu "${gpu_ids[$g]}"
      ) &
      pids[$g]=$!
    done
    for pid in "${pids[@]}"; do
      wait "$pid" || overall_status=1
    done
  fi

  rm -f "$chunk_file"
  offset=$((offset + n))
done

exit "$overall_status"
