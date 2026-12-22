#!/bin/bash
# Entry point for run_goal_instruction.py; see that file for the environment variables it reads.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python3}" "$HERE/run_goal_instruction.py" "$@"
