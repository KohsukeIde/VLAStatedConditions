#!/bin/bash
# Entry point for run_pinned.py; see that file for the environment variables it reads.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python3}" "$HERE/run_pinned.py" "$@"
