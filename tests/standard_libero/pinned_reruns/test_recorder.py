import ast
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import eval_pinned as ep
from pinned_common import LIMITS, validate_arm
from pinned_selftest import retry_test
from conftest import FILLER_SOURCE, SCRATCH, fake_vanilla


class Sink:
    id = 'test'
    def __init__(self):
        self.records = []
    def write(self, r):
        self.records.append(dict(r))


def recorder(suite='libero_goal'):
    return ep.EpisodeRecorder(Sink(), 'pi05', suite, 'pinned', 0, 'text', {'n_action_steps': 50})


def begin(r, seed=0, counter=0):
    r.begin(seed, counter)
    r.verify_pin([seed], [seed])
    r.settled()
    r.seen('text')


@pytest.mark.parametrize('suite,limit', LIMITS.items())
@pytest.mark.parametrize('success_at_cap', [False, True])
def test_each_cap_and_success_on_final_action(suite, limit, success_at_cap):
    r = recorder(suite)
    begin(r)
    for step in range(limit):
        r.action()
        r.finish_step(success_at_cap and step == limit - 1)
        assert len(r.sink.records) == int(step == limit - 1)
    r.assert_closed(1)
    assert r.sink.records[0]['steps'] == limit
    with pytest.raises(ValueError):
        r.finish_step(True)


@pytest.mark.parametrize('op', [lambda r: r.begin(1, 0), lambda r: (r.begin(0, 0), r.begin(1, 1)),
    lambda r: (r.begin(0, 0), r.assert_closed()), lambda r: (r.begin(0, 0), r.verify_pin([1], [0])),
    lambda r: (r.begin(0, 0), r.settled()), lambda r: (begin(r), r.finish_step(False, True))])
def test_recorder_refusals(op):
    with pytest.raises(ValueError):
        op(recorder())


def test_attempt_lifecycle(tmp_path, monkeypatch):
    assert retry_test(tmp_path)['attempts'] == 3
    a = ep.Attempt(tmp_path)
    assert not a.pointer.exists()
    a.write({'state': 0})
    def fail(*args):
        raise OSError('before rename')
    monkeypatch.setattr(ep.os, 'replace', fail)
    with pytest.raises(OSError):
        a.publish()
    assert not a.pointer.exists()
    assert len(list(tmp_path.glob('pinned_episodes.attempt-*.jsonl'))) == 4
    b = ep.Attempt(tmp_path)
    b.abort()
    with pytest.raises(ValueError):
        b.publish()


def test_suffix_reference(filler, tmp_path):
    ep.check_strings(filler)
    tree = ast.parse(FILLER_SOURCE.read_text())
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'suffix')
    scope = {'hashlib': ep.hashlib, 'FILLER': filler, 'WORDS': 0}
    exec(compile(ast.Module(body=[func], type_ignores=[]), '<reference>', 'exec'), scope)
    for k in (0, 2, 8, 32):
        assert scope['suffix']('test text', k) == ep.suffix('test text', k, filler)
    path = tmp_path / 'filler.py'
    path.write_text('raise RuntimeError()\nFILLER = ' + repr(filler))
    assert ep.read_filler(path) == filler


def cli(suite='libero_goal', n=50, h=None):
    args = ['--env.type=libero', '--env.task=' + suite, '--env.task_ids=[0]', '--eval.batch_size=1',
            '--seed=0', '--eval.n_episodes=' + str(n), '--policy.path=ckpts/pi05', '--output_dir=result']
    return args + ([] if h is None else ['--policy.n_action_steps=' + str(h)])


@pytest.mark.parametrize('suite', LIMITS)
@pytest.mark.parametrize('h', [None, 5, 10, 25])
def test_cli_horizons(suite, h):
    env = dict(POLICY='pi05', ARM='pinned', HORIZON='' if h is None else str(h))
    assert ep.validate_cli(cli(suite, h=h), env)[3] == h


@pytest.mark.parametrize('k', [0, 2, 8, 32])
def test_suffix_arms(k):
    assert validate_arm('libero_object', 'pinsfx' + str(k), None, k) == k
    assert validate_arm('libero_object', 'pinsmokesfx' + str(k), None, k) == k
    for suite, h in [('libero_goal', None), ('libero_object', 10)]:
        with pytest.raises(ValueError):
            validate_arm(suite, 'pinsfx' + str(k), h, k)


@pytest.mark.parametrize('env', [dict(ARM='bad'), dict(HORIZON='50'), dict(SUFFIX_WORDS='1'),
    dict(SUFFIX_WORDS='2'), dict(LEROBOT_FORCE_ASYNC='0'), dict(ARM='pinsmoke'), dict(POLICY='bad')])
def test_bad_cli(env):
    with pytest.raises(ValueError):
        ep.validate_cli(cli(), dict(POLICY='pi05', ARM='pinned', **env) if 'POLICY' not in env and 'ARM' not in env
                        else {**dict(POLICY='pi05', ARM='pinned'), **env})


class Underlying:
    def __init__(self):
        self.received = []
    def set_init_state(self, state):
        self.received.append(np.array(state))
    def step(self, action):
        return {}, 0, bool(action[0]), {}


class FakeEnv:
    def __init__(self, task_suite=None, task_id=0, task_suite_name='libero_goal', n_envs=1):
        self.init_states = True
        self._init_states = np.arange(100).reshape(50, 2)
        self._max_episode_steps = LIMITS[task_suite_name]
        self._reset_stride = n_envs
        self.is_libero_plus = False
        self._task_bddl_file = '/vanilla/task.bddl'
        self.task_description = 'text'
        self.control_mode = 'relative'
        self.init_state_id = 0
        self._env = None
        self.unwrapped = self
    def _ensure_env(self):
        if self._env is None:
            self._env = Underlying()
    def reset(self, seed=None, **kwargs):
        self._ensure_env()
        self._env.set_init_state(self._init_states[self.init_state_id % 50])
        self.init_state_id += 1
        for _ in range(10):
            self._env.step([0])
        return {}, {}
    def step(self, action):
        obs, reward, success, info = self._env.step(action)
        if success:
            self.reset()
        return obs, reward, success, False, {'is_success': success}


@pytest.mark.parametrize('suite', LIMITS)
def test_composed_route_settles_and_counter(suite, filler):
    sink = Sink()
    _, undo = ep.patch_class(FakeEnv, sink, 'pi05', suite, 'pinned', 0, filler, '/vanilla',
                             ['text'] * 10, {'n_action_steps': 25})
    try:
        env = FakeEnv(task_suite_name=suite)
        for e in range(3):
            env.reset(seed=e)
            assert env._pinned.current['steps'] == 0
            assert env._pinned.current['counter_before_pin'] == (0 if e == 0 else e + 1)
            assert np.array_equal(env._env.received[-1], env._init_states[e])
            env._pinned.seen('text')
            env.step([1])
            assert len(sink.records) == e + 1 and sink.records[-1]['steps'] == 1
        env.reset(seed=3)
        env._pinned.seen('text')
        for _ in range(LIMITS[suite]):
            env.step([0])
        env._pinned.assert_closed(4)
        with pytest.raises(ValueError, match='outside active'):
            env.step([0])
    finally:
        undo()


def test_policy_capture_is_noninvasive():
    config = SimpleNamespace(n_action_steps=25, chunk_size=50)
    policy = SimpleNamespace(config=config)
    calls = []
    def build(cfg, env_cfg, rename_map=None):
        calls.append((cfg, env_cfg, rename_map))
        return policy
    meta = {'default_horizon': 50}
    persisted = []
    f = ep.wrap_make_policy(build, meta, lambda: persisted.append(dict(meta)), 25)
    assert f(config, 'env', {'a': 'b'}) is policy
    assert calls == [(config, 'env', {'a': 'b'})] and meta['n_action_steps'] == 25
    assert config.__dict__ == dict(n_action_steps=25, chunk_size=50)
    with pytest.raises(ValueError, match='horizon'):
        ep.wrap_make_policy(build, {'default_horizon': 50}, lambda: None, 10)(config, 'env')


def test_sync_rollout_no_copy(filler, monkeypatch):
    sink = Sink()
    _, undo = ep.patch_class(FakeEnv, sink, 'pi05', 'libero_goal', 'pinned', 0, filler,
                             '/vanilla', ['text'] * 10, {'n_action_steps': 50})
    class Sync:
        num_envs = 1
        def __init__(self):
            self.envs = [FakeEnv()]
    monkeypatch.setitem(sys.modules, 'gymnasium', SimpleNamespace(vector=SimpleNamespace(SyncVectorEnv=Sync)))
    try:
        env = Sync()
        obs = {'task': ['text']}
        def rollout(env, env_preprocessor, preprocessor):
            env.envs[0].reset(seed=0)
            assert env_preprocessor(obs) is obs
            env.envs[0].step([1])
        ep.wrap_rollout(rollout)(env, lambda o: o, lambda o: o)
        assert sink.records[0]['task_seen_by_preprocessor'] == 'text'
        with pytest.raises(ValueError, match='synchronous'):
            ep.wrap_rollout(rollout)(object(), lambda o: o, lambda o: o)
    finally:
        undo()


def test_imports_without_cluster():
    code = ('import eval_pinned,pinned_selftest,pinned_launch,pinned_aggregate,pinned_config_check; '
            'import sys; assert not {"lerobot","libero","torch","gymnasium","mujoco"} & set(sys.modules)')
    r = subprocess.run([sys.executable, '-c', code], cwd=str(SCRATCH), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_effective_main_build_and_publication(tmp_path, monkeypatch, filler):
    """Exercise wrapper main against the reference evaluator's factory call shape."""
    from conftest import make_cell
    from pinned_config_check import file_record
    cell = ('pi05', 'libero_object', None, None, 0)
    out, previous, meta = make_cell(tmp_path, cell, True)
    monkeypatch.chdir(tmp_path)
    language = meta['original_instruction']
    class Env(FakeEnv):
        def __init__(self, task_suite=None, task_id=0, task_suite_name='libero_object', n_envs=1):
            super().__init__(task_suite, task_id, task_suite_name, n_envs)
            self.task_description = language
            self._task_bddl_file = meta['bddl']['path']
    class Sync:
        num_envs = 1
        def __init__(self):
            self.envs = [Env()]
    definition = SimpleNamespace(language=language, problem_folder='libero_object',
                                 bddl_file=Path(meta['bddl']['path']).name,
                                 init_states_file=Path(meta['init_states']['path']).name)
    suite = SimpleNamespace(n_tasks=10, get_task=lambda t: definition)
    module = SimpleNamespace(__file__=meta['libero_py']['path'], LiberoEnv=Env,
                             TASK_SUITE_MAX_STEPS=LIMITS, _get_suite=lambda s: suite)
    calls = []
    def make_env(config, n_envs, use_async_envs):
        assert use_async_envs is True
        calls.append('env')
        return {'libero_object': {0: Sync()}}
    def make_policy(cfg, env_cfg, rename_map=None):
        calls.append('policy')
        return SimpleNamespace(config=cfg)
    def rollout(env, env_preprocessor, preprocessor, seeds):
        leaf = env.envs[0]
        leaf.reset(seed=seeds[0])
        env_preprocessor({'task': [leaf.task_description]})
        leaf.step([1])
    evaluator = SimpleNamespace(__file__=meta['lerobot_eval_py']['path'],
                                make_env=make_env, make_policy=make_policy, rollout=rollout)
    def main():
        env = evaluator.make_env(None, n_envs=1, use_async_envs=True)['libero_object'][0]
        cfg = SimpleNamespace(n_action_steps=50, chunk_size=50, pretrained_path=meta['checkpoint_path'])
        evaluator.make_policy(cfg=cfg, env_cfg=None, rename_map={})
        for e in range(2):
            evaluator.rollout(env, lambda x: x, lambda x: x, [e])
        (out / 'eval_info.json').write_text(json.dumps({'per_task': [dict(task_id=0,
              metrics={'successes': [True, True]})]}))
    evaluator.main = main
    modules = {'_reuse_readbuf': SimpleNamespace(), '_gc_at_reset': SimpleNamespace(),
               'lerobot': SimpleNamespace(), 'lerobot.envs': SimpleNamespace(libero=module),
               'lerobot.scripts': SimpleNamespace(lerobot_eval=evaluator),
               'libero': SimpleNamespace(), 'libero.libero': SimpleNamespace(
                   get_libero_path=lambda kind: str(fake_vanilla(tmp_path))),
               'gymnasium': SimpleNamespace(vector=SimpleNamespace(SyncVectorEnv=Sync))}
    for name, value in modules.items():
        monkeypatch.setitem(sys.modules, name, value)
    monkeypatch.setenv('POLICY', 'pi05')
    monkeypatch.setenv('ARM', 'pinsmoke')
    for name in ('HORIZON', 'SUFFIX_WORDS', 'PINNED_SELFTEST', 'LEROBOT_FORCE_ASYNC'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, 'argv', ['eval_pinned.py'] + [arg for arg in cli('libero_object', 2)
                                                       if not arg.startswith('--output_dir')] +
                        ['--output_dir=' + str(out)])
    monkeypatch.setattr(ep, 'read_filler', lambda: filler)
    assert ep.run_main() == 0
    pointer = json.loads(previous.pointer.read_text())
    assert pointer['attempt_id'] != previous.id and calls == ['env', 'policy']
    records = [json.loads(line) for line in (out / pointer['attempt_file']).read_text().splitlines()]
    assert [r['counter_before_pin'] for r in records] == [0, 2]
    assert all(r['horizon'] == 50 and r['steps'] == 1 for r in records)
    metadata = json.loads((out / ('pinned_config.attempt-' + pointer['attempt_id'] + '.json')).read_text())
    assert metadata['n_action_steps'] == metadata['default_horizon'] == 50
    assert metadata['libero_py'] == file_record(module.__file__)
    assert metadata['lerobot_eval_py'] == file_record(evaluator.__file__)


def test_invalid_attempt_removes_previous_pointer_before_imports(tmp_path, monkeypatch):
    a = ep.Attempt(tmp_path)
    a.publish()
    monkeypatch.setattr(sys, 'argv', ['eval_pinned.py', '--output_dir=' + str(tmp_path)])
    monkeypatch.delenv('PINNED_SELFTEST', raising=False)
    with pytest.raises(ValueError, match='env.type'):
        ep.run_main()
    assert not a.pointer.exists()


def test_help_and_missing_values(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['eval_pinned.py', '--help'])
    assert ep.run_main() == 0
    assert 'LIBERO_VANILLA_ROOT' in capsys.readouterr().out
    with pytest.raises(ValueError, match='missing value'):
        ep.cli_values(['--output_dir'])
    with pytest.raises(ValueError, match='LIBERO_VANILLA_ROOT'):
        ep.vanilla_root({})
