#!/usr/bin/env python3
"""LIBERO-Goal instruction-swap evaluator. Pure components import without LeRobot.

Called by run_libero_eval.sh with LeRobot's lerobot_eval arguments; episode e of a task runs on
benchmark initial state e (0..49) in order, with the instruction of GOAL_CONDITION (orig, sfx2,
sfx8, wrong, empty), and records the ten goal predicates of the suite before and during every
episode. Output: <output_dir>/goal_episodes.attempt-<id>.jsonl and goal_episodes.final.json.

Environment: POLICY, ARM (goalinstr_<condition>), GOAL_CONDITION, LIBERO_VANILLA_ROOT (the LIBERO
checkout whose BDDL files must be the ones loaded), GOAL_SELFTEST=1 for the GPU self-test.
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

CONDITIONS = ('orig', 'sfx2', 'sfx8', 'wrong', 'empty')
POLICIES = ('molmoact2', 'smolvla_plus', 'smolvla', 'xvla', 'pi0', 'evo1', 'pi05', 'vlajepa')
LANGUAGES = (
    'open the middle drawer of the cabinet', 'put the bowl on the stove',
    'put the wine bottle on top of the cabinet', 'open the top drawer and put the bowl inside',
    'put the bowl on top of the cabinet', 'push the plate to the front of the stove',
    'put the cream cheese in the bowl', 'turn on the stove', 'put the bowl on the plate',
    'put the wine bottle on the rack',
)
EXPECTED_SUFFIX8 = (
    'perhaps otherwise certainly usually rather somewhat eventually briefly',
    'perhaps otherwise certainly usually rather somewhat eventually briefly',
    'altogether instead presumably meanwhile perhaps otherwise certainly usually',
    'otherwise certainly usually rather somewhat eventually briefly apparently',
    'indeed thereby likewise moreover namely hence besides altogether',
    'eventually briefly apparently indeed thereby likewise moreover namely',
    'perhaps otherwise certainly usually rather somewhat eventually briefly',
    'eventually briefly apparently indeed thereby likewise moreover namely',
    'rather somewhat eventually briefly apparently indeed thereby likewise',
    'indeed thereby likewise moreover namely hence besides altogether',
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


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


def instruction(condition, task, languages, filler):
    require(condition in CONDITIONS, 'unknown GOAL_CONDITION: ' + str(condition))
    require(len(languages) == 10 and 0 <= task < 10, 'expected ten Goal tasks')
    if condition == 'orig':
        return languages[task]
    if condition == 'wrong':
        return languages[(task + 1) % 10]
    if condition == 'empty':
        return ''
    return suffix(languages[task], int(condition[3:]), filler)


def check_strings(filler):
    obj = 'pick up the alphabet soup and place it in the basket'
    require(suffix(obj, 2, filler) == obj + ' instead presumably', 'Object filler mismatch')
    for i, base in enumerate(LANGUAGES):
        for k in (2, 8):
            require(instruction('sfx%d' % k, i, LANGUAGES, filler) ==
                    base + ' ' + ' '.join(EXPECTED_SUFFIX8[i].split()[:k]), 'Goal filler mismatch')
        require(instruction('wrong', i, LANGUAGES, filler) == LANGUAGES[(i + 1) % 10],
                'derangement mismatch')


class Attempt:
    """Each process invalidates the prior pointer before opening its diagnostic file."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.pointer = self.directory / 'goal_episodes.final.json'
        self.pointer.unlink(missing_ok=True)
        self.id = '%d-%d' % (os.getpid(), time.time_ns())
        self.path = self.directory / ('goal_episodes.attempt-' + self.id + '.jsonl')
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
    def __init__(self, sink, policy, condition, task, text):
        self.sink, self.policy, self.condition, self.task, self.text = sink, policy, condition, task, text
        self.next_seed = 0
        self.current = None
        self.recording = False
        self.pin_expected = None
        self.pin_calls = 0

    def begin(self, seed, counter):
        require(self.current is None, 'open episode at seeded reset')
        require(type(seed) is int and seed == self.next_seed and 0 <= seed < 50,
                'rollout seeds must be sequential from zero, within 0..49')
        self.current = dict(policy=self.policy, condition=self.condition, task=self.task,
                            episode=seed, state=seed, pinned_state=seed, pin_exact=False,
                            counter_before_pin=int(counter), instruction=self.text,
                            success=False, steps=0, start=None, hit=[False] * 10,
                            first_hit=[None] * 10, task_seen_by_preprocessor=None)
        self.started = time.perf_counter()
        self.pin_expected = seed
        self.pin_calls = 0

    def verify_pin(self, actual, expected):
        import numpy as np
        self.pin_calls += 1
        require(self.pin_calls == 1 and np.array_equal(actual, expected),
                'set_init_state input did not exactly equal the pinned benchmark state')
        self.current['pin_exact'] = True

    def settled(self, flags):
        require(self.pin_calls == 1 and self.current['pin_exact'], 'pin was not verified')
        self.current['start'] = self.flags(flags)
        self.pin_expected = None
        self.recording = True

    @staticmethod
    def flags(flags):
        require(len(flags) == 10, 'expected ten goal flags')
        return [bool(v) for v in flags]

    def seen(self, text):
        require(self.current is not None and self.current['steps'] == 0, 'preprocessor capture too late')
        require(isinstance(text, str), 'preprocessor task must be a string')
        self.current['task_seen_by_preprocessor'] = text
        print('GOAL_INSTRUCTION preprocessor ' + json.dumps(dict(condition=self.condition,
              task=self.task, episode=self.current['episode'], instruction=text)), flush=True)

    def action(self, flags):
        if not self.recording:
            return
        require(self.current is not None and self.current['steps'] < 300, 'step outside open episode')
        r = self.current
        r['steps'] += 1
        for j, flag in enumerate(self.flags(flags)):
            if flag:
                r['hit'][j] = True
                if r['first_hit'][j] is None:
                    r['first_hit'][j] = r['steps']

    def finish_step(self, success, terminated=False, truncated=False):
        r = self.current
        require(r is not None, 'step without seeded rollout reset')
        require(not (terminated or truncated) or success or r['steps'] == 300,
                'unexpected termination without original-task success')
        if success or r['steps'] == 300:
            require(r['steps'] >= 1 and r['task_seen_by_preprocessor'] is not None,
                    'missing post-action step or preprocessor observation')
            r['success'] = bool(success)
            r['elapsed_s'] = time.perf_counter() - self.started
            self.sink.write(r)
            self.current = None
            self.recording = False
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
    for key, expected in [('env.type', 'libero'), ('env.task', 'libero_goal'),
                          ('eval.batch_size', '1'), ('seed', '0')]:
        require(cfg.get(key) == expected, key + ' must be ' + expected)
    ids = ast.literal_eval(cfg.get('env.task_ids', '[]'))
    require(isinstance(ids, list) and len(ids) == 1 and type(ids[0]) is int and
            ids[0] in range(10), 'exactly one Goal task id required')
    require(cfg.get('eval.use_async_envs', 'false').lower() == 'false', 'async refused')
    require(not environ.get('LEROBOT_FORCE_ASYNC'), 'LEROBOT_FORCE_ASYNC override refused')
    require(not environ.get('HORIZON'), 'HORIZON override refused')
    require('policy.n_action_steps' not in cfg, 'policy execution horizon override refused')
    condition = environ.get('GOAL_CONDITION')
    require(condition in CONDITIONS, 'unknown GOAL_CONDITION')
    count = int(cfg['eval.n_episodes'])
    arm = environ.get('ARM', '')
    # goaldiag_ arms are two-episode diagnostics beside the smoke (never aggregated).
    small = arm.startswith('goalsmoke_') or arm.startswith('goaldiag_')
    prefix = arm.split('_', 1)[0] + '_' if small else 'goalinstr_'
    require(arm == prefix + condition, 'unexpected arm name')
    require(count == (2 if small else 50), 'incorrect episode population')
    require(environ.get('POLICY') in POLICIES, 'unknown policy')
    return cfg, ids[0], count


def goal_definitions(suite, root):
    from libero.libero import get_libero_path
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    languages = tuple(suite.get_task(i).language for i in range(10))
    require(languages == LANGUAGES, 'benchmark task order/languages differ from rev-3')
    goals = []
    for i in range(10):
        task = suite.get_task(i)
        path = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
        require(path.resolve().is_relative_to(root.resolve()), 'non-vanilla BDDL path')
        goal = robosuite_parse_problem(str(path))['goal_state']
        require(bool(goal), 'empty BDDL goal')
        goals.append(goal)
    return goals


def evaluate_goals(live, goals):
    # Evaluate every predicate, including the stove's visual-flag update.
    return [all([bool(live._eval_predicate(p)) for p in goal]) for goal in goals]


def patch_class(cls, sink, policy, condition, selected_task, filler, goals, vanilla_root,
                languages=LANGUAGES):
    """Called only after the route's import-time patches. Also usable with a fake class."""
    orig_init, orig_reset, orig_step, orig_ensure = cls.__init__, cls.reset, cls.step, cls._ensure_env
    init_sig = inspect.signature(orig_init)
    instances = []

    @functools.wraps(orig_init)
    def init(self, *args, **kwargs):
        bound = init_sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        p = bound.arguments
        require(p['task_suite_name'] == 'libero_goal' and p['task_id'] == selected_task,
                'unexpected suite or task')
        require(p['n_envs'] == 1, 'n_envs must be one')
        require(not instances, 'multiple environments in a single-task process')
        orig_init(self, *args, **kwargs)
        require(self.init_states and self._init_states is not None and len(self._init_states) == 50,
                '50 enabled benchmark init states required')
        require(self._max_episode_steps == 300 and self._reset_stride == 1, 'invalid episode limit/stride')
        require(not self.is_libero_plus and
                Path(self._task_bddl_file).resolve().is_relative_to(Path(vanilla_root).resolve()),
                'vanilla LIBERO required')
        require(self.task_description == languages[selected_task], 'unexpected original instruction')
        self.task_description = instruction(condition, selected_task, languages, filler)
        self._goal = EpisodeRecorder(sink, policy, condition, selected_task, self.task_description)
        instances.append(self)
        print('GOAL_INSTRUCTION ' + json.dumps(dict(condition=condition, task=selected_task,
                                                   instruction=self.task_description)), flush=True)

    def ensure(self):
        orig_ensure(self)
        env = self._env
        if getattr(env, '_goal_hooked', False):
            return
        step, set_state = env.step, env.set_init_state

        def underlying_step(*args, **kwargs):
            result = step(*args, **kwargs)
            if self._goal.recording:
                self._goal.action(evaluate_goals(env.env, goals))
            return result

        def pin(state, *args, **kwargs):
            if self._goal.pin_expected is not None:
                self._goal.verify_pin(state, self._init_states[self._goal.pin_expected])
            return set_state(state, *args, **kwargs)

        env.step, env.set_init_state, env._goal_hooked = underlying_step, pin, True

    def reset(self, seed=None, **kwargs):
        rec = self._goal
        was_recording = rec.recording
        rec.recording = False
        if seed is not None:
            rec.begin(seed, self.init_state_id)
            self.init_state_id = seed
        try:
            result = orig_reset(self, seed=seed, **kwargs)
            if seed is not None:
                rec.settled(evaluate_goals(self._env.env, goals))
            return result
        finally:
            if seed is None:
                rec.recording = was_recording

    def step(self, action):
        require(self._goal.recording, 'step outside active rollout')
        before = self._goal.current['steps']
        result = orig_step(self, action)
        require(self._goal.current['steps'] == before + 1, 'expected one underlying control step')
        self._goal.finish_step(bool(result[4]['is_success']), bool(result[2]), bool(result[3]))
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
        require(hasattr(leaf, '_goal'), 'unpatched rollout environment')
        processor = bound.arguments['env_preprocessor']
        first = True

        def capture(observation):
            nonlocal first
            if first:
                require(len(observation['task']) == 1, 'unexpected preprocessor batch')
                leaf._goal.seen(observation['task'][0])
                first = False
            return call_processor(processor, observation, 'env_preprocessor', leaf._goal)

        bound.arguments['env_preprocessor'] = capture
        policy_processor = bound.arguments['preprocessor']
        bound.arguments['preprocessor'] = lambda obs: call_processor(
            policy_processor, obs, 'preprocessor', leaf._goal)
        result = original(*bound.args, **bound.kwargs)
        leaf._goal.assert_closed()
        return result
    return rollout


def call_processor(processor, observation, stage, recorder):
    first = recorder.current is not None and recorder.current['steps'] == 0
    # Copying the observation to re-run a rejecting processor is opt-in (GOAL_EMPTY_REPRO=1).
    # In the first smoke every empty-instruction cell but one hit the route's silent renderer
    # abort near step 50, on every retry, while the same models under other conditions and the
    # route's history (392 of 400 vanilla cells without an abort) did not; the step-0 deepcopy
    # is the only code path specific to that condition. The smoke also showed that no model's
    # processor rejects the empty string, so production does not need the reproduction.
    repro = os.environ.get('GOAL_EMPTY_REPRO') == '1'
    saved = None
    if repro and first and recorder.condition == 'empty':
        from copy import deepcopy
        saved = deepcopy(observation)
    try:
        result = processor(observation)
    except Exception as exc:
        from aggregate_goal_instruction import empty_error
        error = type(exc).__name__ + ': ' + str(exc)
        if recorder.condition == 'empty' and first and empty_error(error):
            reproduced = False
            if saved is not None:
                try:
                    processor(saved)
                except Exception as second:
                    reproduced = type(second) is type(exc) and str(second) == str(exc)
            print('GOAL_PROCESSOR_REJECTION ' + json.dumps(dict(
                condition='empty', instruction='', stage=stage, error=error,
                reproduced=reproduced)), flush=True)
        raise
    if first:
        # Report visible textual fallbacks without claiming to decode tokenized prompts.
        value = result.get('task') if isinstance(result, dict) else None
        print('GOAL_INSTRUCTION processor_output ' + json.dumps(dict(
            stage=stage, task=recorder.task, value=value), default=str), flush=True)
    return result


def run_main():
    if any(word in ('-h', '--help') for word in sys.argv[1:]):
        print(__doc__.strip())
        return 0
    # Invalidate the final pointer before validation/imports can fail on a replacement attempt.
    args = cli_values(sys.argv[1:])
    selftest = os.environ.get('GOAL_SELFTEST') == '1' or '--selftest' in sys.argv
    out = Path(args.get('output_dir', 'outputs/goal_selftest')) if selftest else Path(args['output_dir'])
    if selftest:
        from goal_selftest import run
        return run(out, '--selftest-child' in sys.argv)
    attempt = Attempt(out)
    try:
        cfg, task, count = validate_cli(sys.argv[1:], os.environ)
        # These patch LiberoEnv at import; never move below method capture.
        import _reuse_readbuf  # noqa: F401
        import _gc_at_reset  # noqa: F401
        from lerobot.envs import libero as module
        from lerobot.scripts import lerobot_eval
        filler = read_filler()
        check_strings(filler)
        suite = module._get_suite('libero_goal')
        root = vanilla_root()
        goals = goal_definitions(suite, root)
        instances, _ = patch_class(module.LiberoEnv, attempt, os.environ['POLICY'],
                                  os.environ['GOAL_CONDITION'], task, filler, goals, root)
        # Guard the effective factory parameters, including environment overrides.
        make_env = lerobot_eval.make_env

        @functools.wraps(make_env)
        def guarded_make_env(*args, **kwargs):
            # lerobot_eval passes use_async_envs=True by default; with n_envs == 1 and no
            # LEROBOT_FORCE_ASYNC (refused above) _make_vec_env_cls downgrades to Sync, which the
            # post-construction check below verifies on the object actually built.
            require(kwargs.get('n_envs') == 1, 'effective batch override refused')
            result = make_env(*args, **kwargs)
            require(set(result) == {'libero_goal'} and set(result['libero_goal']) == {task},
                    'effective task selection differs')
            import gymnasium as gym
            vec = result['libero_goal'][task]
            require(isinstance(vec, gym.vector.SyncVectorEnv) and vec.num_envs == 1,
                    'effective vector environment is not synchronous singleton')
            return result

        lerobot_eval.make_env = guarded_make_env
        lerobot_eval.rollout = wrap_rollout(lerobot_eval.rollout)
        lerobot_eval.main()
        require(len(instances) == 1, 'expected one environment')
        instances[0]._goal.assert_closed(count)
        require((out / 'eval_info.json').is_file(), 'normal return without eval_info.json')
        attempt.publish()
    except BaseException:
        attempt.abort()
        raise
    return 0


if __name__ == '__main__':
    sys.exit(run_main())
