#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
    echo 'Usage: bash reproduce/check.sh OUT_DIR' >&2
    exit 2
fi
PACKAGE="$(cd "$(dirname "$0")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
"${PYTHON:-python3}" "$PACKAGE/scripts/check_outputs.py" "$1"
"${PYTHON:-python3}" "$PACKAGE/scripts/check_summaries_against_episodes.py" "$1"
