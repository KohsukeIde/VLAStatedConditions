from __future__ import annotations

import sys
from pathlib import Path


# tests/simplerenv/ -> repo root -> experiments/simplerenv_real_robot/
REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = REPO_ROOT / "experiments" / "simplerenv_real_robot"
for directory in (EXPERIMENT_DIR, EXPERIMENT_DIR / "reference"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
