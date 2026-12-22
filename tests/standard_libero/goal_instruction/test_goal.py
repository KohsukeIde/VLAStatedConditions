import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import eval_goal_instruction as gi
from goal_selftest import retry_test
from conftest import FILLER_SOURCE, SCRATCH


def test_filler_ast_and_memo(filler, tmp_path):
    gi.check_strings(filler)
    path = tmp_path / 'unsafe.py'
    path.write_text('raise RuntimeError("must not execute")\nFILLER = ' + repr(filler))
    assert gi.read_filler(path) == filler
    for i, base in enumerate(gi.LANGUAGES):
        assert gi.instruction('orig', i, gi.LANGUAGES, filler) == base
        assert gi.instruction('empty', i, gi.LANGUAGES, filler) == ''
        assert gi.instruction('wrong', i, gi.LANGUAGES, filler) != base
    assert len({gi.instruction('wrong', i, gi.LANGUAGES, filler) for i in range(10)}) == 10
    with pytest.raises(ValueError):
        gi.instruction('bad', 0, gi.LANGUAGES, filler)
    path.write_text('FILLER = tuple(range(20))')
    with pytest.raises(ValueError):
        gi.read_filler(path)


def test_exact_reference_suffix(filler):
    # Extract only the function/constant, never execute the reference's import-time patches.
    import ast
    import hashlib
    tree = ast.parse(FILLER_SOURCE.read_text())
    namespace = {'hashlib': hashlib, 'FILLER': filler, 'WORDS': 0}
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'suffix')
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<reference suffix>', 'exec'), namespace)
    for text in gi.LANGUAGES + ('pick up the alphabet soup and place it in the basket', '', ' x '):
        for k in (0, 2, 8):
            assert namespace['suffix'](text, k) == gi.suffix(text, k, filler)


class Sink:
    def __init__(self):
        self.records = []

    def write(self, record):
        self.records.append(json.loads(json.dumps(record)))


def recorder(sink=None):
    return gi.EpisodeRecorder(sink or Sink(), 'pi05', 'orig', 0, gi.LANGUAGES[0])


def begin(rec, seed=0, counter=0):
    rec.begin(seed, counter)
    rec.verify_pin(np.array([seed]), np.array([seed]))
    rec.settled([False] * 10)
    rec.seen(gi.LANGUAGES[0])


def test_state_machine_terminal_hit_and_cutoff():
    sink = Sink()
    rec = recorder(sink)
    begin(rec)
    rec.action([False] * 10)
    rec.finish_step(False)
    rec.action([True] + [False] * 9)
    rec.finish_step(True, terminated=True)
    assert len(sink.records) == 1
    assert sink.records[0]['first_hit'] == [2] + [None] * 9
    assert sink.records[0]['steps'] == 2
    with pytest.raises(ValueError, match='step without'):
        rec.finish_step(True)
    begin(rec, 1, 2)
    for step in range(300):
        rec.action([False] * 9 + [step in (9, 20)])
        rec.finish_step(False)
    rec.assert_closed(2)
    assert len(sink.records) == 2
    assert sink.records[-1]['first_hit'][-1] == 10
    assert sink.records[-1]['steps'] == 300


def test_start_hit_separate_reset_suppression():
    rec = recorder()
    rec.begin(0, 0)
    rec.verify_pin([0], [0])
    rec.action([True] * 10)
    assert rec.current['steps'] == 0
    rec.settled([True] * 10)
    rec.seen('text')
    rec.action([False] * 10)
    assert rec.current['hit'] == [False] * 10
    assert rec.current['start'] == [True] * 10
    rec.recording = False
    rec.action([True] * 10)
    assert rec.current['steps'] == 1


@pytest.mark.parametrize('operation,match', [
    (lambda r: r.begin(1, 0), 'sequential'),
    (lambda r: (r.begin(0, 0), r.begin(1, 1)), 'open episode'),
    (lambda r: (r.begin(0, 0), r.assert_closed()), 'open episode'),
    (lambda r: (r.begin(0, 0), r.verify_pin([1], [0])), 'exactly equal'),
    (lambda r: (r.begin(0, 0), r.settled([False] * 10)), 'pin was not'),
    (lambda r: (begin(r), r.finish_step(False, terminated=True)), 'unexpected termination'),
])
def test_state_machine_refusals(operation, match):
    with pytest.raises(ValueError, match=match):
        operation(recorder())


def test_retry_killed_and_stale_pointer(tmp_path):
    result = retry_test(tmp_path)
    assert result['attempts'] == 3


def test_atomic_replacement_failure(tmp_path, monkeypatch):
    first = gi.Attempt(tmp_path)
    first.publish()
    second = gi.Attempt(tmp_path)
    assert not first.pointer.exists()
    second.write({'state': 0})
    def fail(*args):
        raise OSError('interrupted before rename')
    monkeypatch.setattr(gi.os, 'replace', fail)
    with pytest.raises(OSError):
        second.publish()
    assert not first.pointer.exists()
    assert first.path.exists() and second.path.exists()
    assert list(tmp_path.glob('*.tmp-*'))


def test_attempts_unique_and_no_publish_after_abort(tmp_path):
    a = gi.Attempt(tmp_path)
    a.abort()
    b = gi.Attempt(tmp_path)
    assert a.id != b.id
    with pytest.raises(ValueError):
        a.publish()
    b.publish()
    assert json.loads(b.pointer.read_text())['attempt_id'] == b.id


class FakeUnderlying:
    def __init__(self):
        self.env = self
        self.flags = [False] * 10
        self.received = []

    def _eval_predicate(self, predicate):
        return self.flags[predicate]

    def set_init_state(self, state):
        self.received.append(np.array(state).copy())
        self.flags = [False] * 10

    def step(self, action):
        self.flags = [bool(action[0])] + [False] * 8 + [True]
        return {}, 0, self.flags[0], {}


class FakeEnv:
    def __init__(self, task_suite=None, task_id=0, task_suite_name='libero_goal', n_envs=1):
        self.task_id = task_id
        self.init_states = True
        self._init_states = np.arange(100).reshape(50, 2)
        self._max_episode_steps, self._reset_stride = 300, n_envs
        self.is_libero_plus = False
        self._task_bddl_file = '/vanilla/task.bddl'
        self.task_description = gi.LANGUAGES[task_id]
        self.init_state_id = 0
        self._env = None
        self.unwrapped = self

    def _ensure_env(self):
        if self._env is None:
            self._env = FakeUnderlying()

    def reset(self, seed=None, **kwargs):
        self._ensure_env()
        self._env.set_init_state(self._init_states[self.init_state_id % 50])
        self.init_state_id += 1
        for _ in range(10):
            self._env.step([0])
        return {}, {'is_success': False}

    def step(self, action):
        self._ensure_env()
        obs, reward, success, info = self._env.step(action)
        if success:
            self.reset()
        return obs, reward, success, False, {'is_success': success}


@pytest.fixture
def patched(filler):
    sink = Sink()
    instances, undo = gi.patch_class(FakeEnv, sink, 'pi05', 'orig', 0, filler,
                                     [[j] for j in range(10)], '/vanilla')
    try:
        yield sink, instances
    finally:
        undo()


def test_composed_hooks_real_route_shape(patched):
    sink, _ = patched
    env = FakeEnv()
    for seed in range(4):
        env.reset(seed=seed)
        assert env._goal.current['steps'] == 0  # settle steps do not count
        assert env._goal.current['start'][9]
        assert np.array_equal(env._env.received[-1], env._init_states[seed])
        assert env._goal.current['counter_before_pin'] == (0 if seed == 0 else seed + 1)
        env._goal.seen(env.task_description)
        env.step(np.array([1]))
        assert len(sink.records) == seed + 1
        assert sink.records[-1]['hit'][0]  # preserved across success-triggered reset
        assert sink.records[-1]['first_hit'][0] == 1
    env.reset(seed=4)
    env._goal.seen(env.task_description)
    for _ in range(300):
        env.step(np.array([0]))
    env._goal.assert_closed(5)
    assert sink.records[-1]['steps'] == 300
    with pytest.raises(ValueError, match='outside active'):
        env.step(np.array([0]))


def test_runtime_guards(patched):
    with pytest.raises(ValueError, match='n_envs'):
        FakeEnv(n_envs=2)
    with pytest.raises(ValueError, match='suite or task'):
        FakeEnv(task_suite_name='libero_object')
    env = FakeEnv()
    with pytest.raises(ValueError, match='multiple environments'):
        FakeEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError, match='open episode'):
        env.reset(seed=1)


def test_import_patch_composition(filler):
    reset = FakeEnv.reset
    calls = []
    def earlier_reset(self, *args, **kwargs):
        calls.append('earlier import-time patch')
        return reset(self, *args, **kwargs)
    FakeEnv.reset = earlier_reset
    _, undo = gi.patch_class(FakeEnv, Sink(), 'pi05', 'orig', 0, filler,
                            [[j] for j in range(10)], '/vanilla')
    try:
        FakeEnv().reset(seed=0)
        assert calls == ['earlier import-time patch']
    finally:
        undo()
        FakeEnv.reset = reset


def test_preprocessor_boundary(patched, monkeypatch, capsys):
    class Sync:
        def __init__(self):
            self.envs = [FakeEnv()]
            self.num_envs = 1
    monkeypatch.setitem(sys.modules, 'gymnasium', SimpleNamespace(vector=SimpleNamespace(SyncVectorEnv=Sync)))
    env = Sync()
    observed = []
    def rollout(env, env_preprocessor, preprocessor, seeds=None):
        leaf = env.envs[0]
        leaf.reset(seed=seeds[0])
        for _ in range(2):
            obs = env_preprocessor({'task': [leaf.task_description]})
            preprocessor(obs)
        leaf.step([1])
        return 'finished'
    def processor(obs):
        observed.append(obs['task'][0])
        return obs
    result = gi.wrap_rollout(rollout)(env, processor, processor, seeds=[0])
    assert result == 'finished'
    assert observed == [gi.LANGUAGES[0]] * 4
    assert patched[0].records[0]['task_seen_by_preprocessor'] == gi.LANGUAGES[0]
    assert capsys.readouterr().out.count('GOAL_INSTRUCTION preprocessor ') == 1


def test_empty_processor_rejection(capsys, monkeypatch):
    rec = gi.EpisodeRecorder(Sink(), 'pi05', 'empty', 0, '')
    begin(rec)
    calls = []
    def processor(obs):
        calls.append(1)
        raise ValueError('task text must not be empty')
    monkeypatch.setenv('GOAL_EMPTY_REPRO', '1')
    with pytest.raises(ValueError):
        gi.call_processor(processor, {'task': ['']}, 'preprocessor', rec)
    assert len(calls) == 2
    assert '"reproduced": true' in capsys.readouterr().out


def test_empty_processor_rejection_without_copy(capsys, monkeypatch):
    # Default production path: no observation copy, the rejection is logged unreproduced.
    rec = gi.EpisodeRecorder(Sink(), 'pi05', 'empty', 0, '')
    begin(rec)
    calls = []
    def processor(obs):
        calls.append(1)
        raise ValueError('task text must not be empty')
    monkeypatch.delenv('GOAL_EMPTY_REPRO', raising=False)
    with pytest.raises(ValueError):
        gi.call_processor(processor, {'task': ['']}, 'preprocessor', rec)
    assert len(calls) == 1
    assert '"reproduced": false' in capsys.readouterr().out


def test_diagnostic_arm_accepted_with_two_episodes():
    env = {'POLICY': 'xvla', 'ARM': 'goaldiag_empty', 'GOAL_CONDITION': 'empty'}
    argv = [a.replace('--eval.n_episodes=50', '--eval.n_episodes=2') for a in valid_cli()]
    assert gi.validate_cli(argv, env)[1:] == (0, 2)
    with pytest.raises(ValueError):
        gi.validate_cli(valid_cli(), env)


def valid_cli():
    return ['--env.type=libero', '--env.task=libero_goal', '--env.task_ids=[0]',
            '--eval.batch_size=1', '--seed=0', '--eval.n_episodes=50', '--output_dir=result']


def test_cli_validation():
    env = {'POLICY': 'pi05', 'ARM': 'goalinstr_orig', 'GOAL_CONDITION': 'orig'}
    assert gi.validate_cli(valid_cli(), env)[1:] == (0, 50)
    for key, value in [('LEROBOT_FORCE_ASYNC', '0'), ('HORIZON', '50'), ('GOAL_CONDITION', 'bad')]:
        with pytest.raises(ValueError):
            gi.validate_cli(valid_cli(), dict(env, **{key: value}))
    for arg in ('--eval.use_async_envs=true', '--env.task_ids=[0,1]', '--seed=1', '--eval.batch_size=8'):
        key = arg.split('=')[0]
        with pytest.raises(ValueError):
            gi.validate_cli([a for a in valid_cli() if not a.startswith(key + '=')] + [arg], env)


@pytest.mark.parametrize('attribute,value,match', [
    ('init_states', False, '50 enabled'),
    ('_init_states', np.zeros((49, 2)), '50 enabled'),
    ('_max_episode_steps', 299, 'episode limit'),
    ('_task_bddl_file', '/other/tree/task.bddl', 'vanilla'),
    ('is_libero_plus', True, 'vanilla'),
    ('task_description', 'different benchmark order', 'original instruction'),
])
def test_effective_environment_guards(filler, attribute, value, match):
    class Altered(FakeEnv):
        def __init__(self, task_suite=None, task_id=0, task_suite_name='libero_goal', n_envs=1):
            super().__init__(task_suite, task_id, task_suite_name, n_envs)
            setattr(self, attribute, value)
    _, undo = gi.patch_class(Altered, Sink(), 'pi05', 'orig', 0, filler,
                            [[j] for j in range(10)], '/vanilla')
    try:
        with pytest.raises(ValueError, match=match):
            Altered()
    finally:
        undo()


def test_pure_modules_import_without_cluster_libraries():
    code = ('import eval_goal_instruction, goal_selftest, goal_launch, aggregate_goal_instruction; '
            'import sys; assert not any(k.split(".")[0] in '
            '{"lerobot", "libero", "mujoco", "torch", "gymnasium"} for k in sys.modules)')
    result = subprocess.run([sys.executable, '-c', code], cwd=str(SCRATCH),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
