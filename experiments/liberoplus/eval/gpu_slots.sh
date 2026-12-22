#!/bin/bash
# Run independent evaluation cells over the visible GPUs. Sourced by the launchers.
#
#   run_cells <file>      one shell command per line; cell k runs in slot (k mod N)
#
# N = NUM_GPUS, default the number of visible GPUs (nvidia-smi), else 1. Slot i uses GPU i: the
# worker exports CUDA_VISIBLE_DEVICES and MUJOCO_EGL_DEVICE_ID to the i-th visible GPU (the i-th
# entry of a CUDA_VISIBLE_DEVICES the caller set, else index i). Cells in one slot run one after
# another. Every cell is an independent process with its own fixed seed, so the assignment of cells
# to slots does not affect any outcome. DRY_RUN=1 prints the cells instead of running them.
gpu_list() {
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' '
  elif command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' '
  fi
}

run_cells() {
  local file=$1 total slot k cmd
  local gpus=($(gpu_list))
  [ "${#gpus[@]}" -eq 0 ] && gpus=(0)
  local n="${NUM_GPUS:-${#gpus[@]}}"
  total=$(grep -c . "$file" || true)
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "DRY_RUN: $total cell(s) over $n slot(s), GPUs: ${gpus[*]}"
    cat "$file"
    return 0
  fi
  if [ "$total" -eq 0 ]; then
    echo "nothing to run: every cell has its output"
    return 0
  fi
  echo "running $total cell(s) over $n slot(s)"
  for (( slot=0; slot<n; slot++ )); do
    (
      export CUDA_VISIBLE_DEVICES="${gpus[$slot]:-$slot}"
      export MUJOCO_EGL_DEVICE_ID="$CUDA_VISIBLE_DEVICES"
      k=0
      while IFS= read -r cmd; do
        [ -z "$cmd" ] && continue
        if (( k % n == slot )); then
          eval "$cmd" || echo "CELL_FAILED slot=$slot: $cmd" >&2
        fi
        k=$((k + 1))
      done < "$file"
    ) &
  done
  wait
}
