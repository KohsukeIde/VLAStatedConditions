"""CPU-only coverage of the replication population, instructions, routing and estimators."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
STANDARD = ROOT / 'experiments/standard_libero'
PAIRED = ROOT / 'experiments/liberoplus/pairedrng'
sys.path[:0] = [str(STANDARD), str(PAIRED), str(STANDARD / 'analysis')]
from make_random_word_vocab import instruction_tokens, vocabulary, EXCLUDED
from random_words import draw_words
from pinned_common import full_cells, arm_name, cell_dir
from pinned_launch import assignments
from make_pairedrng_worklist import worklist, MODELS, SUITES, SEEDS, CONDITIONS
from pairedrng_launch import launch
from pairedrng_all_models import load, summarize


@pytest.fixture
def rosters(tmp_path):
    for suite in SUITES:
        (tmp_path / f'pairedrng_ids_{suite}.json').write_text(json.dumps({'ids': list(range(0, 200, 2))}))
    return tmp_path


def test_vocabulary():
    words = (STANDARD / 'random_word_vocab.txt').read_text().splitlines()
    assert len(words) == len(set(words)) == 200
    assert all(w.isalpha() and w.islower() for w in words)
    assert not set(words) & (instruction_tokens() | EXCLUDED)
    assert words == vocabulary()


def test_draws():
    for task in range(10):
        for episode in range(50):
            draws = [draw_words(d, 'libero_object', task, episode) for d in (1, 2, 3)]
            assert len({tuple(w) for w in draws}) == 3
            assert all(len(set(w)) == 2 for w in draws)
            assert draws[0] == draw_words(1, 'libero_object', task, episode)


def test_block5(tmp_path):
    cells = full_cells((5,))
    assert len(cells) == len(set(cells)) == 240
    assert len(full_cells()) == 1360  # Existing default blocks unchanged.
    assert not {arm_name(c[3]) for c in cells} & {arm_name(c[3]) for c in full_cells((3,))}
    for cell in cells:
        env = assignments(cell)
        assert env['SUFFIX_WORDS'] == '2' and env['EPISODES'] == '50' and env['SEED'] == '0'
        assert env['HORIZON'] == '' and env['ARM'] in str(cell_dir(tmp_path, cell))
    import os
    proc = subprocess.run([sys.executable, str(STANDARD / 'run_pinned.py'), '--dry-run'],
                          env=dict(os.environ, WORK_ROOT=str(tmp_path), LIBERO_VANILLA_ROOT=str(tmp_path),
                                   BLOCKS='5', CUDA_VISIBLE_DEVICES='0', NUM_GPUS='1', TASKS='', CELL_FILTER=''),
                          capture_output=True, text=True, check=True)
    assert '240 cells selected' in proc.stdout
    assert len([l for l in proc.stdout.splitlines() if l.startswith('run ')]) == 240


def test_worklist(rosters):
    rows = list(worklist(rosters))
    assert len(rows) == 960
    assert len({(r['model'], r['suite'], r['condition'], r['seed'], r['start']) for r in rows}) == 960
    for model in MODELS:
        for suite in SUITES:
            for condition in CONDITIONS:
                for seed in SEEDS:
                    selected = [r for r in rows if (r['model'], r['suite'], r['condition'], r['seed']) ==
                                (model, suite, condition, seed)]
                    assert [i for r in selected for i in r['ids']] == list(range(0, 200, 2))
                    assert all(r['count'] == 25 and 'run_pairedrng.sh' in r['command'] for r in selected)


@pytest.mark.parametrize('model', MODELS)
def test_launcher(rosters, model, capsys):
    env = dict(WORK_ROOT=str(rosters), PAIREDRNG_IDS_DIR=str(rosters), MODEL=model,
               SUITE='libero_object', CONDITION='repaired', SEED='202', START='25', COUNT='25', DRY_RUN='1')
    assert launch(env) == 0
    output = capsys.readouterr().out
    assert 'seed202' in output and 'sel100_25_49' in output
    assert 'LEROBOT_INSTANCE_SEED=202' in output
    assert ('venvOFT' if model in ('oft', 'oftplus_sii') else 'venvLP') in output
    if model == 'molmoact2':
        assert 'wrist_image' in output
    if model == 'smolvla_plus':
        assert 'BACKBONE=smolvla' in output


def test_legacy_and_sliced_loading(rosters):
    ids = list(range(100))
    root = rosters / 'eval/pairedrng/libero_object'
    legacy = root / 'smolvla_r1/shipped/chunk_sel100/eval_info.json'
    def write(path, selected):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'per_task': [dict(task_id=i, metrics={'successes': [bool(i % 2)]})
                                               for i in selected]}))
    write(legacy, ids)
    expected = np.array([i % 2 for i in ids])
    assert np.array_equal(load(rosters, 'libero_object', 'smolvla', 101, 'shipped', ids), expected)
    for start in range(0, 100, 25):
        write(root / f'smolvla_seed101/shipped/chunk_sel100_{start}_{start+24}/eval_info.json', ids[start:start+25])
    assert np.array_equal(load(rosters, 'libero_object', 'smolvla', 101, 'shipped', ids), expected)
    write(root / 'smolvla_seed101/shipped/chunk_duplicate/eval_info.json', [0])
    with pytest.raises(ValueError, match='overlapping'):
        load(rosters, 'libero_object', 'smolvla', 101, 'shipped', ids)


def test_bootstraps():
    a = np.zeros((3, 100))
    b = np.ones((3, 100))
    row = summarize(a, b, [np.arange(100)])
    assert row['effect_pp'] == 100
    assert row['instance_ci95'] == row['seed_ci95'] == [100, 100]
    assert row['across_seed_sd_pp'] == 0
    assert summarize(a, a, [np.arange(100)])['effect_pp'] == 0
    from random_words import instruction
    assert instruction('task', 1, 'libero_object', 0, 0)[0].startswith('task ')


def test_episode_instruction_and_validation(tmp_path, monkeypatch):
    import eval_pinned as ep
    import pinned_aggregate as aggregate
    from random_words import instruction

    class Underlying:
        def set_init_state(self, state):
            return None
        def step(self, action):
            return None

    class Env:
        def __init__(self, task_suite_name='libero_object', task_id=0, n_envs=1):
            self.init_states = True
            self._init_states = np.arange(100).reshape(50, 2)
            self._max_episode_steps, self._reset_stride = 280, 1
            self.is_libero_plus = False
            self._task_bddl_file = str(tmp_path / 'task.bddl')
            self.task_description, self.control_mode = 'task', 'relative'
            self.init_state_id, self._env = 0, Underlying()
        def _ensure_env(self):
            pass
        def reset(self, seed=None):
            self._ensure_env()
            self._env.set_init_state(self._init_states[self.init_state_id % 50])
            self.init_state_id += 1
            return {'task': self.task_description}, {}
        def step(self, action):
            self._env.step(action)
            self.reset()  # LeRobot's success reset must not change the recorded suffix.
            return {}, 0, True, False, {'is_success': True}

    cell = ('pi0', 'libero_object', None, 'rw2d2', 0)
    directory = cell_dir(tmp_path, cell)
    sink = ep.Attempt(directory)
    meta = dict(attempt_id=sink.id, policy='pi0', suite='libero_object', arm='rw2d2',
                task=0, horizon=None, suffix_words=2, n_action_steps=50, original_instruction='task')
    _, undo = ep.patch_class(Env, sink, 'pi0', 'libero_object', 'rw2d2', 0, ep.read_filler(),
                             tmp_path, ['task'] * 10, meta, 2)
    try:
        env = Env()
        for episode in range(50):
            obs, _ = env.reset(seed=episode)
            text, words = instruction('task', 2, 'libero_object', 0, episode)
            assert obs['task'] == text
            env._pinned.seen(obs['task'])
            env.step([1])
            assert sink.records[-1]['words'] == words
        env._pinned.assert_closed(50)
    finally:
        undo()
    (directory / f'pinned_config.attempt-{sink.id}.json').write_text(json.dumps(meta))
    (directory / 'eval_info.json').write_text(json.dumps({'per_task': [dict(task_id=0,
        metrics={'successes': [True] * 50})]}))
    sink.publish()
    monkeypatch.setattr(aggregate, 'validate_metadata', lambda *args: None)
    records, _, _ = aggregate.load_cell(tmp_path, cell)
    assert len(records) == 50
    records[0]['words'] = ['incorrect', 'provenance']
    sink.path.write_text(''.join(json.dumps(r) + '\n' for r in records))
    with pytest.raises(ValueError, match='provenance'):
        aggregate.load_cell(tmp_path, cell)


def test_oft_hook_seed_and_failure(tmp_path, monkeypatch):
    import random
    path = ROOT / 'experiments/liberoplus/oft/pairedrng_hook.py'
    spec = importlib.util.spec_from_file_location('pairedrng_hook', path)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    torch_seeds = []
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(manual_seed=torch_seeds.append,
                         cuda=SimpleNamespace(is_available=lambda: True, manual_seed_all=torch_seeds.append)))
    draws = []
    env = SimpleNamespace(reset=lambda: None)
    cfg = SimpleNamespace(num_trials_per_task=1, initial_states_path='DEFAULT')
    module = SimpleNamespace(log_message=lambda *a: None)
    def episode(cfg, env, task_description):
        env.reset()
        draws.append((random.random(), np.random.random()))
        return True, []
    def task(cfg, task_suite, task_id):
        return module.run_episode(cfg, env, 'instruction')
    module.run_task, module.run_episode = task, episode
    publish = hook.install(module, 101, tmp_path)
    for tid in (9, 2, 9):
        module.run_task(cfg, SimpleNamespace(_ids=[tid]), 0)
    assert draws[0] == draws[2] and draws[0] != draws[1]
    assert torch_seeds[0] == torch_seeds[1] == (101 * 1000003 + 9 * 7919) % (2**31 - 1)
    with pytest.raises(ValueError, match='slice'):
        publish([9, 2])
    with pytest.raises(RuntimeError, match='Episode error'):
        module.log_message('Episode error: simulator failure')
    publish([9, 2, 9])
    assert [r['task_id'] for r in json.loads((tmp_path / 'eval_info.json').read_text())['per_task']] == [9, 2, 9]


def test_all_model_analysis_cli(rosters):
    for model in MODELS:
        for suite in SUITES:
            for seed in SEEDS:
                for condition in CONDITIONS:
                    path = rosters / f'eval/pairedrng/{suite}/{model}_seed{seed}/{condition}/chunk_sel100_0_99/eval_info.json'
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps({'per_task': [dict(task_id=i, metrics={'successes': [condition == 'repaired']})
                                                           for i in range(0, 200, 2)]}))
    out = rosters / 'report.txt'
    subprocess.run([sys.executable, str(PAIRED / 'pairedrng_analyze.py'), '--all-models',
                    '--results', str(rosters), '--out', str(out)], check=True, capture_output=True)
    payload = json.loads(out.with_suffix('.json').read_text())
    assert len(payload['rows']) == 50
    assert all(r['effect_pp'] == 100 for r in payload['rows'])
