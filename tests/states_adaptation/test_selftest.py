"""Tests of self-test evidence and process lifecycle; no LeRobot or GPU import."""
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments' / 'states' / 'scratch'))
import pin_cert_selftest as st


def test_exact_shift_and_unchanged_columns():
    standard = np.arange(50 * 15, dtype=float).reshape(50, 15) / 17
    shifted = standard.copy()
    shifted[:, 10] += 0.04
    shifted[:, 11] -= 0.08
    assert st.verify_shift(standard, shifted, 0.04, -0.08) == {
        'rows': 50, 'columns': 15, 'changed_columns': [10, 11],
        'dx': 0.04, 'dy': -0.08, 'exact': True}


@pytest.mark.parametrize('defect', ['double', 'other_column', 'unshifted', 'shape', 'row_count'])
def test_shift_rejects_wrong_transform(defect):
    standard = np.arange(50 * 15, dtype=float).reshape(50, 15)
    shifted = standard.copy()
    shifted[:, 10] += 0.04
    shifted[:, 11] -= 0.08
    if defect == 'double':
        shifted[:, 10] += 0.04
    elif defect == 'other_column':
        shifted[19, 12] += 0.01
    elif defect == 'unshifted':
        shifted = standard.copy()
    elif defect == 'shape':
        shifted = shifted[:, :-1]
    else:
        standard, shifted = standard[:20], shifted[:20]
    with pytest.raises(ValueError):
        st.verify_shift(standard, shifted, 0.04, -0.08)


def test_shift_env_restores_after_failure(monkeypatch):
    monkeypatch.setenv('RS_DX', 'original')
    monkeypatch.delenv('RS_DY', raising=False)
    monkeypatch.setenv('RS_TASK', '8')
    monkeypatch.setenv('RS_IDX', '20')
    with pytest.raises(RuntimeError):
        with st.shift_environment(0.04, -0.08):
            assert {key: os.environ[key] for key in ('RS_DX', 'RS_DY', 'RS_TASK', 'RS_IDX')} == {
                'RS_DX': '0.04', 'RS_DY': '-0.08', 'RS_TASK': '0', 'RS_IDX': '10'}
            raise RuntimeError('diagnostic')
    assert os.environ['RS_DX'] == 'original'
    assert 'RS_DY' not in os.environ
    assert os.environ['RS_TASK'] == '8' and os.environ['RS_IDX'] == '20'


def test_real_killed_attempt_invalidates_final_pointer(tmp_path):
    report = st.retry_test(tmp_path)
    assert report['attempts'] == 3
    assert report['killed_returncode'] == -signal.SIGKILL
    assert report['stale_pointer_invalidated'] is True
    pointer = json.loads((tmp_path / 'pinned_episodes.final.json').read_text())
    assert pointer['attempt_id'] == report['final_attempt']
    attempts = list(tmp_path.glob('pinned_episodes.attempt-*.jsonl'))
    diagnostics = [json.loads(path.read_text().strip())['diagnostic'] for path in attempts]
    assert sorted(diagnostics) == ['first', 'killed', 'third']


@pytest.mark.parametrize('returncode,child_passed,expected', [
    (0, True, 0), (0, False, 1), (-6, True, 1), (-9, None, 1),
])
def test_parent_requires_clean_child_exit_and_report(tmp_path, monkeypatch,
                                                     returncode, child_passed, expected):
    (tmp_path / st.REPORT_NAME).write_text('{"passed":true}')
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        assert not (tmp_path / st.REPORT_NAME).exists(), 'stale self-test gate remained visible'
        directory = Path(command[command.index('--output-dir') + 1])
        if child_passed is not None:
            (directory / st.REPORT_NAME).write_text(json.dumps({'passed': child_passed}))
        return SimpleNamespace(returncode=returncode)

    monkeypatch.setattr(st.subprocess, 'run', fake_run)
    assert st.run(tmp_path) == expected
    assert len(calls) == 1, 'the self-test must run once, with no rendering-mode variants'
    report = json.loads((tmp_path / st.REPORT_NAME).read_text())
    assert report['passed'] is (expected == 0)
    assert report['children'][0]['returncode'] == returncode
    assert '--child' in calls[0][0]
    assert not any(arg.startswith('LEROBOT_GC_AT_RESET') for arg in calls[0][0])


def test_child_failure_publishes_failed_evidence(tmp_path, monkeypatch):
    def fail(out):
        raise ValueError('wrong bank')
    monkeypatch.setattr(st, 'child_tests', fail)
    with pytest.raises(ValueError, match='wrong bank'):
        st.run(tmp_path, child=True)
    report = json.loads((tmp_path / st.REPORT_NAME).read_text())
    assert report['passed'] is False and 'wrong bank' in report['error']


def test_selftest_start_seed_population():
    assert st.START_SEEDS == (0, 1, 2, 9)
    for seed in st.START_SEEDS:
        item = st.item_for(seed)
        assert item['seed'] == seed and item['n_episodes'] == 20
        assert item['expected']['n_action_steps'] == 50


class FakeOffscreen:
    def __init__(self):
        self.pins = []

    def set_init_state(self, state):
        self.pins.append(np.array(state, copy=True))
        return {}

    def step(self, action):
        return {}, 0, False, {}

    def check_success(self):
        return False


class FakeLibero:
    """Small simulator substitute, retaining the LeRobot 0.5.2 success-reset lifecycle."""
    def __init__(self, task_suite, task_id, task_suite_name, n_envs=1):
        self.init_states = True
        self._init_states = np.array(task_suite, copy=True)
        self.is_libero_plus = False
        self._max_episode_steps = 280
        self._reset_stride = n_envs
        self.control_mode = 'relative'
        self.task_description = 'pick up the alphabet soup and place it in the basket'
        self.init_state_id = 0
        self._env = None

    def _ensure_env(self):
        if self._env is None:
            self._env = FakeOffscreen()

    def reset(self, seed=None, **kwargs):
        self._ensure_env()
        self._env.set_init_state(self._init_states[self.init_state_id % 50])
        self.init_state_id += 1
        for _ in range(10):
            self._env.step([0])
        return {}, {'is_success': False}

    def step(self, action):
        self._env.step(action)
        success = self._env.check_success()
        if success:
            self.reset()
        return {}, int(success), success, False, {'is_success': success}

    def close(self):
        pass


@pytest.mark.parametrize('seed', st.START_SEEDS)
def test_seeded_runtime_gate_with_fake_simulator(tmp_path, seed):
    bank = np.arange(50 * 15, dtype=float).reshape(50, 15)
    bank[:, 10] += 0.04
    bank[:, 11] -= 0.08
    report = st.seeded_reset_test(SimpleNamespace(LiberoEnv=FakeLibero), bank,
                                  tmp_path, seed, bank)
    assert report['states'] == list(range(20))
    assert report['counters'] == [0] + list(range(2, 21))
    assert report['steps'] == [1] * 20


def test_runtime_cap_gate_with_fake_simulator(tmp_path):
    bank = np.arange(50 * 15, dtype=float).reshape(50, 15)
    report = st.cap_test(SimpleNamespace(LiberoEnv=FakeLibero), bank, tmp_path)
    assert report['steps'] == 280 and report['records'] == 1
    assert report['after_cap_rejected'] and report['published']
