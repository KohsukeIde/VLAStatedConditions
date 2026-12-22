from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRATCH = REPO_ROOT / 'experiments/goal_instruction'
sys.path.insert(0, str(SCRATCH))

# eval_goal_instruction.py's own default filler source (the ran PULL version, shipped alongside it).
FILLER_SOURCE = SCRATCH / 'eval_suffix_instruction.py'


@pytest.fixture
def filler():
    from eval_goal_instruction import read_filler
    return read_filler(FILLER_SOURCE)
