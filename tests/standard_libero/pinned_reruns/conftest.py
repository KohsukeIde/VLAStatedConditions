import ast
import json
import os
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRATCH = REPO_ROOT / 'experiments/standard_libero'
sys.path.insert(0, str(SCRATCH))

# eval_pinned.py's own default filler source, shipped alongside it.
FILLER_SOURCE = SCRATCH / 'eval_suffix_instruction.py'

# make_cell() below builds a synthetic cell that matches a real one closely enough for these
# pure-Python tests, using the real vanilla-LIBERO benchmark task-name map so the fake bddl/
# pruned_init filenames it writes are the real ones. Point LIBERO_VANILLA_ROOT at a LIBERO checkout
# (setup/liberoplus_env/setup_env.sh prints it) to run the tests that build synthetic cells.
VANILLA_ROOT = os.environ.get('LIBERO_VANILLA_ROOT')


def fake_vanilla(root):
    """The synthetic LIBERO checkout a test's cells refer to."""
    return Path(root) / 'LIBERO-vanilla'


@pytest.fixture(autouse=True)
def _vanilla_env(tmp_path, monkeypatch):
    # The aggregator and evaluator read LIBERO_VANILLA_ROOT; every test's cells live under tmp_path.
    monkeypatch.setenv('LIBERO_VANILLA_ROOT', str(fake_vanilla(tmp_path)))


@pytest.fixture
def filler():
    from eval_pinned import read_filler
    return read_filler(FILLER_SOURCE)


def _task_map():
    if not VANILLA_ROOT:
        pytest.skip('set LIBERO_VANILLA_ROOT to a vanilla LIBERO checkout to run tests that '
                     'build synthetic cells (see setup/liberoplus_env in this repository)')
    mapsrc = Path(VANILLA_ROOT) / 'libero/libero/benchmark/libero_suite_task_map.py'
    return mapsrc, ast.literal_eval(ast.parse(mapsrc.read_text()).body[0].value)


def make_cell(root, cell=('pi05', 'libero_object', None, None, 0), smoke=False, extend=False, cap=True):
    from eval_pinned import Attempt, suffix, read_filler, atomic_json
    from pinned_common import cell_dir, arm_name, population, DEFAULTS, LIMITS
    from pinned_config_check import file_record
    p, s, h, k, t = cell
    directory = cell_dir(root, cell, smoke)
    mapsrc, task_map = _task_map()
    vanilla = fake_vanilla(root)
    mappath = vanilla / 'libero/libero/benchmark/libero_suite_task_map.py'
    mappath.parent.mkdir(parents=True, exist_ok=True)
    mappath.write_text(mapsrc.read_text())
    name = task_map[s][t]
    text = name[name.find('SCENE') + (8 if 'SCENE10' in name else 7):] if name[0].isupper() else name
    text = text.replace('_', ' ')
    ckpt = root / 'ckpts' / p / 'config.json'
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(json.dumps({'n_action_steps': DEFAULTS[p], 'chunk_size': 50}))
    files = {'checkpoint_config': ckpt, 'libero_py': root / 'libero.py', 'lerobot_eval_py': root / 'lerobot_eval.py',
             'bddl': vanilla / s / (name + '.bddl'), 'init_states': vanilla / s / (name + '.pruned_init')}
    for key, path in files.items():
        if key == 'checkpoint_config':
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('(:language ' + text.capitalize() + ')' if key == 'bddl' else key)
    a = Attempt(directory)
    meta = dict(attempt_id=a.id, policy=p, suite=s, arm=arm_name(k, smoke), task=t, horizon=h, suffix_words=k,
                checkpoint_path=str(ckpt.parent), default_horizon=DEFAULTS[p], n_action_steps=h or DEFAULTS[p],
                chunk_size=50, control_mode='absolute' if p == 'xvla' else 'relative', rename_map={},
                original_instruction=text, **{key: file_record(path) for key, path in files.items()})
    atomic_json(directory / ('pinned_config.attempt-' + a.id + '.json'), meta)
    n = population(cell, smoke, extend)
    instruction = suffix(text, k or 0, read_filler(FILLER_SOURCE))
    for e in range(n):
        success = e % 2 == 0 if cap else True
        prev_success = (e - 1) % 2 == 0 if cap else True
        a.write(dict(policy=p, suite=s, arm=arm_name(k, smoke), horizon=h or DEFAULTS[p], suffix_words=k,
                     task=t, episode=e, state=e, pin_exact=True, counter_before_pin=0 if e == 0 else e + int(prev_success),
                     instruction=instruction, task_seen_by_preprocessor=instruction, success=success,
                     steps=1 if success else LIMITS[s], elapsed_s=1.0 if success else LIMITS[s] / 2))
    a.publish()
    (directory / 'eval_info.json').write_text(json.dumps({'per_task': [dict(task_id=t, task_group=s,
        metrics={'successes': [r['success'] for r in a.records]})]}))
    return directory, a, meta
