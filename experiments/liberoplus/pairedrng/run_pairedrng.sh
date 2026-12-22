#!/bin/bash
# One GPU, one selected slice; configure MODEL SUITE CONDITION SEED START COUNT.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${WORK_ROOT:?set WORK_ROOT}" "${MODEL:?set MODEL}" "${SUITE:?set SUITE}"
: "${CONDITION:?set CONDITION to shipped or repaired}" "${SEED:?set SEED}"
export START="${START:-0}" COUNT="${COUNT:-25}"
export MODEL SUITE CONDITION SEED WORK_ROOT
exec python3 "$HERE/pairedrng_launch.py"
