#!/usr/bin/env python3
"""Fixed-order evaluator for standard LIBERO, derived from the Goal-instruction recorder.

Called by run_libero_eval.sh with LeRobot's lerobot_eval arguments; episode e of a task runs on
benchmark initial state e (0..49) in order, and every episode is written to
<output_dir>/pinned_episodes.attempt-<id>.jsonl with the configuration record
pinned_config.attempt-<id>.json; pinned_episodes.final.json points at the attempt that completed.

Environment: POLICY, ARM (pinned or pinsfx<k>), HORIZON (empty for the checkpoint default),
SUFFIX_WORDS (k, suffix arms only), LIBERO_VANILLA_ROOT (the LIBERO checkout whose BDDL and
initial-state files must be the ones loaded), PINNED_SELFTEST=1 for the GPU self-test.
"""
import ast
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

from pinned_common import LIMITS, POLICIES, require, validate_arm


def vanilla_root(environ=None):
    """The LIBERO checkout the benchmark assets must come from (LIBERO_VANILLA_ROOT)."""
    environ = os.environ if environ is None else environ
    value = environ.get('LIBERO_VANILLA_ROOT')
    require(bool(value), 'set LIBERO_VANILLA_ROOT to the vanilla LIBERO checkout')
    return Path(value).resolve()


def read_filler(path=None):
    path = Path(path) if path else Path(__file__).with_name('eval_suffix_instruction.py')
    tree = ast.parse(path.read_text())
    values = [ast.literal_eval(n.value) for n in tree.body
              if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'FILLER'
                                                    for t in n.targets)]
    require(len(values) == 1, 'expected one literal FILLER assignment')
    words = values[0]
    require(isinstance(words, tuple) and len(words) == 20 and
            all(isinstance(w, str) and w.isalpha() for w in words), 'invalid FILLER')
    return words


def suffix(text, k, filler):
    base = (text or '').strip()
    if k <= 0 or not base:
        return base
    h = int(hashlib.sha256(base.encode('utf-8')).hexdigest()[:8], 16)
    return base + ' ' + ' '.join(filler[(h + i) % len(filler)] for i in range(k))


def check_strings(filler):
    obj = 'pick up the alphabet soup and place it in the basket'
    require(suffix(obj, 2, filler) == obj + ' instead presumably', 'Object filler mismatch')


class Attempt:
    """Each process invalidates the prior pointer before opening its diagnostic file."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.pointer = self.directory / 'pinned_episodes.final.json'
        self.pointer.unlink(missing_ok=True)
        self.id = '%d-%d' % (os.getpid(), time.time_ns())
        self.path = self.directory / ('pinned_episodes.attempt-' + self.id + '.jsonl')
        self.file = self.path.open('x')
        self.records = []
        self.started = time.time()

    def write(self, record):
        require(not self.file.closed, 'attempt already closed')
        record = dict(record, attempt_id=self.id)
        self.file.write(json.dumps(record, allow_nan=False) + '\n')
        self.file.flush()
        self.records.append(record)

    def abort(self):
        self.file.close()

    def publish(self):
        require(not self.file.closed, 'attempt already closed')
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()
        atomic_json(self.pointer, {'attempt_id': self.id, 'attempt_file': self.path.name,
                                  'started_at': self.started, 'finished_at': time.time()})


def atomic_json(path, payload):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp-%d-%d' % (os.getpid(), time.time_ns()))
    with temp.open('x') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(temp), str(path))


class EpisodeRecorder:
    def __init__(self, sink, policy, suite, arm, task, text, metadata, suffix_words=None):
        self.sink, self.policy, self.suite, self.arm = sink, policy, suite, arm
        self.task, self.text, self.metadata, self.suffix_words = task, text, metadata, suffix_words
        self.limit = LIMITS[suite]
        self.next_seed = 0
        self.current = None
        self.recording = False
        self.pin_expected = None
        self.pin_calls = 0

    def begin(self, seed, counter):
        require(self.current is None, 'open episode at seeded reset')
        require(type(seed) is int and seed == self.next_seed and 0 <= seed < 50,
                'rollout seeds must be sequential from zero, within 0..49')
        horizon = self.metadata['n_action_steps']
        require(type(horizon) is int and horizon > 0, 'loaded policy horizon missing')
        self.current = dict(policy=self.policy, suite=self.suite, arm=self.arm, horizon=horizon,
            suffix_words=self.suffix_words, task=self.task, episode=seed, state=seed,
            pin_exact=False, counter_before_pin=int(counter), instruction=self.text,
            success=False, steps=0, task_seen_by_preprocessor=None)
        self.started = time.perf_counter()
        self.pin_expected, self.pin_calls = seed, 0

    def verify_pin(self, actual, expected):
        import numpy as np
        self.pin_calls += 1
        require(self.pin_calls == 1 and np.array_equal(actual, expected),
                'set_init_state input did not exactly equal the pinned benchmark state')
        self.current['pin_exact'] = True

    def settled(self):
        require(self.pin_calls == 1 and self.current['pin_exact'], 'pin was not verified')
        self.pin_expected = None
        self.recording = True

    def seen(self, text):
        require(self.current is not None and self.current['steps'] == 0, 'preprocessor capture too late')
        require(isinstance(text, str), 'preprocessor task must be a string')
        self.current['task_seen_by_preprocessor'] = text
        print('PINNED_INSTRUCTION preprocessor ' + json.dumps(dict(arm=self.arm,
              task=self.task, episode=self.current['episode'], instruction=text,
              attempt_id=self.sink.id)), flush=True)

    def action(self):
        if not self.recording:
            return
        require(self.current is not None and self.current['steps'] < self.limit, 'step outside open episode')
        self.current['steps'] += 1

    def finish_step(self, success, terminated=False, truncated=False):
        r = self.current
        require(r is not None, 'step without seeded rollout reset')
        require(not (terminated or truncated) or success or r['steps'] == self.limit,
                'unexpected termination without original-task success')
        if success or r['steps'] == self.limit:
            require(r['steps'] >= 1 and r['task_seen_by_preprocessor'] is not None,
                    'missing post-action step or preprocessor observation')
            r['success'] = bool(success)
            r['elapsed_s'] = time.perf_counter() - self.started
            self.sink.write(r)
            self.current, self.recording = None, False
            self.next_seed += 1

    def assert_closed(self, expected=None):
        require(self.current is None, 'open episode at process/rollout exit')
        if expected is not None:
            require(self.next_seed == expected, 'incorrect completed episode count')


def cli_values(argv):
    result = {}
    it = iter(argv)
    for word in it:
        if not word.startswith('--'):
            continue
        key, sep, value = word[2:].partition('=')
        if not sep:
            value = 'true' if key.startswith('selftest') else next(it, None)
        require(value is not None, 'missing value for CLI argument: ' + key)
        require(key not in result, 'duplicate CLI argument: ' + key)
        result[key] = value
    return result


def validate_cli(argv, environ):
    cfg = cli_values(argv)
    for key, expected in [('env.type', 'libero'), ('eval.batch_size', '1'), ('seed', '0')]:
        require(cfg.get(key) == expected, key + ' must be ' + expected)
    suite = cfg.get('env.task')
    ids = ast.literal_eval(cfg.get('env.task_ids', '[]'))
    require(isinstance(ids, list) and len(ids) == 1 and type(ids[0]) is int and ids[0] in range(10),
            'exactly one task id required')
    require(cfg.get('eval.use_async_envs', 'false').lower() == 'false', 'async refused')
    require(not environ.get('LEROBOT_FORCE_ASYNC'), 'LEROBOT_FORCE_ASYNC override refused')
    horizon = int(environ['HORIZON']) if environ.get('HORIZON') else None
    k = int(environ['SUFFIX_WORDS']) if environ.get('SUFFIX_WORDS') else None
    arm = environ.get('ARM', '')
    k = validate_arm(suite, arm, horizon, k)
    require(cfg.get('policy.n_action_steps') == (str(horizon) if horizon else None),
            'CLI horizon differs from HORIZON')
    policy = environ.get('POLICY')
    require(policy in POLICIES, 'unknown policy')
    count = int(cfg['eval.n_episodes'])
    smoke = arm.startswith('pinsmoke')
    cap_smoke = smoke and policy == 'pi0' and suite == 'libero_10' and horizon == 25
    require(count in ((4, 8) if cap_smoke else (2,) if smoke else (50,)), 'incorrect episode population')
    require(not smoke or ids == [0], 'smoke must use task zero')
    require(cfg.get('policy.path') == 'ckpts/' + policy, 'unexpected checkpoint path')
    return cfg, ids[0], count, horizon, k


def patch_class(cls, sink, policy, suite_name, arm, selected_task, filler, vanilla_root,
                languages, metadata, suffix_words=None):
    """Called only after the route's import-time patches. Also usable with a fake class."""
    orig_init, orig_reset, orig_step, orig_ensure = cls.__init__, cls.reset, cls.step, cls._ensure_env
    init_sig = inspect.signature(orig_init)
    instances = []

    @functools.wraps(orig_init)
    def init(self, *args, **kwargs):
        bound = init_sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        p = bound.arguments
        require(p['task_suite_name'] == suite_name and p['task_id'] == selected_task,
                'unexpected suite or task')
        require(p['n_envs'] == 1, 'n_envs must be one')
        require(not instances, 'multiple environments in a single-task process')
        orig_init(self, *args, **kwargs)
        require(self.init_states and self._init_states is not None and len(self._init_states) == 50,
                '50 enabled benchmark init states required')
        require(self._max_episode_steps == LIMITS[suite_name] and self._reset_stride == 1, 'invalid episode limit/stride')
        require(not self.is_libero_plus and
                Path(self._task_bddl_file).resolve().is_relative_to(Path(vanilla_root).resolve()),
                'vanilla LIBERO required')
        require(self.task_description == languages[selected_task], 'unexpected original instruction')
        metadata['control_mode'] = self.control_mode
        self.task_description = suffix(languages[selected_task], suffix_words or 0, filler)
        self._pinned = EpisodeRecorder(sink, policy, suite_name, arm, selected_task,
                                       self.task_description, metadata, suffix_words)
        instances.append(self)
        print('PINNED_INSTRUCTION ' + json.dumps(dict(arm=arm, task=selected_task,
                                                   instruction=self.task_description)), flush=True)

    def ensure(self):
        orig_ensure(self)
        env = self._env
        if getattr(env, '_pinned_hooked', False):
            return
        step, set_state = env.step, env.set_init_state

        def underlying_step(*args, **kwargs):
            result = step(*args, **kwargs)
            if self._pinned.recording:
                self._pinned.action()
            return result

        def pin(state, *args, **kwargs):
            if self._pinned.pin_expected is not None:
                self._pinned.verify_pin(state, self._init_states[self._pinned.pin_expected])
            return set_state(state, *args, **kwargs)

        env.step, env.set_init_state, env._pinned_hooked = underlying_step, pin, True

    def reset(self, seed=None, **kwargs):
        rec = self._pinned
        was_recording = rec.recording
        rec.recording = False
        if seed is not None:
            if arm in ('rw2d1', 'rw2d2', 'rw2d3'):
                from random_words import instruction
                self.task_description, words = instruction(languages[selected_task], int(arm[-1]),
                                                           suite_name, selected_task, seed)
                rec.text = self.task_description
            rec.begin(seed, self.init_state_id)
            if arm in ('rw2d1', 'rw2d2', 'rw2d3'):
                rec.current.update(words=words, draw=int(arm[-1]), k=2)
            self.init_state_id = seed
        try:
            result = orig_reset(self, seed=seed, **kwargs)
            if seed is not None:
                rec.settled()
            return result
        finally:
            if seed is None:
                rec.recording = was_recording

    def step(self, action):
        require(self._pinned.recording, 'step outside active rollout')
        before = self._pinned.current['steps']
        result = orig_step(self, action)
        require(self._pinned.current['steps'] == before + 1, 'expected one underlying control step')
        self._pinned.finish_step(bool(result[4]['is_success']), bool(result[2]), bool(result[3]))
        return result

    cls.__init__, cls.reset, cls.step, cls._ensure_env = init, reset, step, ensure

    def undo():
        cls.__init__, cls.reset, cls.step, cls._ensure_env = orig_init, orig_reset, orig_step, orig_ensure
    return instances, undo


def wrap_rollout(original):
    sig = inspect.signature(original)

    @functools.wraps(original)
    def rollout(*args, **kwargs):
        import gymnasium as gym
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        env = bound.arguments['env']
        require(isinstance(env, gym.vector.SyncVectorEnv) and env.num_envs == 1,
                'only synchronous single-environment rollouts are allowed')
        leaf = env.envs[0].unwrapped
        require(hasattr(leaf, '_pinned'), 'unpatched rollout environment')
        processor = bound.arguments['env_preprocessor']
        first = True

        def capture(observation):
            nonlocal first
            if first:
                require(len(observation['task']) == 1, 'unexpected preprocessor batch')
                leaf._pinned.seen(observation['task'][0])
                first = False
            return processor(observation)

        bound.arguments['env_preprocessor'] = capture
        result = original(*bound.args, **bound.kwargs)
        leaf._pinned.assert_closed()
        return result
    return rollout


def wrap_make_policy(original, metadata, persist, horizon):
    """Observe the returned policy, without changing config, RNG, or policy construction."""
    sig = inspect.signature(original)

    @functools.wraps(original)
    def make_policy(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        policy = original(*args, **kwargs)
        require('n_action_steps' not in metadata, 'policy built twice')
        if 'checkpoint_path' in metadata:
            require(Path(bound.arguments['cfg'].pretrained_path).resolve() ==
                    Path(metadata['checkpoint_path']), 'built checkpoint path differs from recorded checkpoint')
        value = policy.config.n_action_steps
        require(type(value) is int and value > 0, 'invalid loaded n_action_steps')
        require(value == (horizon if horizon is not None else metadata['default_horizon']),
                'loaded horizon disagrees with arm/checkpoint default')
        metadata.update(n_action_steps=value, chunk_size=getattr(policy.config, 'chunk_size', None),
                        rename_map=bound.arguments.get('rename_map') or {})
        persist()
        return policy
    return make_policy


def run_main():
    if any(word in ('-h', '--help') for word in sys.argv[1:]):
        print(__doc__.strip())
        return 0
    args = cli_values(sys.argv[1:])
    selftest = os.environ.get('PINNED_SELFTEST') == '1' or '--selftest' in sys.argv
    out = Path(args.get('output_dir', 'outputs/pinned_selftest')) if selftest else Path(args['output_dir'])
    if selftest:
        from pinned_selftest import run
        return run(out, '--selftest-child' in sys.argv)
    attempt = Attempt(out)  # Invalidate before validation or imports, including failed replacements.
    try:
        cfg, task, count, horizon, k = validate_cli(sys.argv[1:], os.environ)
        import _reuse_readbuf  # noqa: F401 -- import-time patches precede method capture
        import _gc_at_reset  # noqa: F401
        from lerobot.envs import libero as module
        from lerobot.scripts import lerobot_eval
        from libero.libero import get_libero_path
        from pinned_config_check import file_record
        filler = read_filler()
        check_strings(filler)
        suite_name = cfg['env.task']
        require(module.TASK_SUITE_MAX_STEPS[suite_name] == LIMITS[suite_name], 'route suite limit changed')
        suite = module._get_suite(suite_name)
        require(suite.n_tasks == 10, 'expected ten benchmark tasks')
        root = vanilla_root()
        definition = suite.get_task(task)
        bddl = Path(get_libero_path('bddl_files')) / definition.problem_folder / definition.bddl_file
        states = Path(get_libero_path('init_states')) / definition.problem_folder / Path(definition.init_states_file).name
        require(all(p.resolve().is_relative_to(root.resolve()) for p in (bddl, states)),
                'non-vanilla benchmark assets')
        checkpoint = Path(cfg['policy.path'])
        default = json.loads((checkpoint / 'config.json').read_text())['n_action_steps']
        require(type(default) is int and default > 0, 'missing checkpoint default horizon')
        metadata = dict(attempt_id=attempt.id, policy=os.environ['POLICY'], suite=suite_name,
            arm=os.environ['ARM'], task=task, horizon=horizon, suffix_words=k,
            checkpoint_path=str(checkpoint.resolve()), checkpoint_config=file_record(checkpoint / 'config.json'),
            default_horizon=default, original_instruction=definition.language,
            libero_py=file_record(module.__file__), lerobot_eval_py=file_record(lerobot_eval.__file__),
            bddl=file_record(bddl), init_states=file_record(states))
        meta_path = out / ('pinned_config.attempt-' + attempt.id + '.json')
        def persist():
            atomic_json(meta_path, metadata)
            print('PINNED_CONFIG ' + json.dumps(metadata), flush=True)
        instances, _ = patch_class(module.LiberoEnv, attempt, os.environ['POLICY'], suite_name,
            os.environ['ARM'], task, filler, root, tuple(suite.get_task(i).language for i in range(10)), metadata, k)
        make_env = lerobot_eval.make_env

        @functools.wraps(make_env)
        def guarded_make_env(*args, **kwargs):
            require(kwargs.get('n_envs') == 1, 'effective batch override refused')
            result = make_env(*args, **kwargs)
            require(set(result) == {suite_name} and set(result[suite_name]) == {task},
                    'effective task selection differs')
            import gymnasium as gym
            vec = result[suite_name][task]
            require(isinstance(vec, gym.vector.SyncVectorEnv) and vec.num_envs == 1,
                    'effective vector environment is not synchronous singleton')
            persist()
            return result

        lerobot_eval.make_env = guarded_make_env
        lerobot_eval.make_policy = wrap_make_policy(lerobot_eval.make_policy, metadata, persist, horizon)
        lerobot_eval.rollout = wrap_rollout(lerobot_eval.rollout)
        lerobot_eval.main()
        require(len(instances) == 1, 'expected one environment')
        instances[0]._pinned.assert_closed(count)
        require((out / 'eval_info.json').is_file(), 'normal return without eval_info.json')
        persist()
        attempt.publish()
    except BaseException:
        attempt.abort()
        raise
    return 0


if __name__ == '__main__':
    sys.exit(run_main())
