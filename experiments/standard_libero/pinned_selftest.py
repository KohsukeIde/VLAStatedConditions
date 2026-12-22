"""GPU/EGL tests called by eval_pinned.py; never loads a policy."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from eval_pinned import Attempt, atomic_json, check_strings, patch_class, read_filler, require, vanilla_root
from pinned_common import LIMITS


def retry_test(directory):
    directory = Path(directory)
    first = Attempt(directory)
    first.write({'diagnostic': 'first'})
    first.publish()
    code = ('from eval_pinned import Attempt; import os,signal,sys; '
            'a=Attempt(sys.argv[1]); a.write({"diagnostic":"killed"}); '
            'os.kill(os.getpid(), signal.SIGKILL)')
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parent) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    result = subprocess.run([sys.executable, '-c', code, str(directory)], env=env)
    require(result.returncode == -signal.SIGKILL, 'retry child was not killed')
    require(not first.pointer.exists(), 'stale pointer survived killed replacement')
    third = Attempt(directory)
    third.write({'diagnostic': 'third'})
    third.publish()
    pointer = json.loads(third.pointer.read_text())
    require(pointer['attempt_id'] == third.id and pointer['attempt_file'] == third.path.name,
            'pointer did not select third attempt')
    require(len(list(directory.glob('pinned_episodes.attempt-*.jsonl'))) == 3,
            'diagnostic attempts were lost')
    return {'attempts': 3, 'killed_returncode': result.returncode, 'final_attempt': third.id}


def force_stove_on(live, goal):
    import numpy as np
    baseline = live.sim.data.qpos.copy()
    for name in live.sim.model.joint_names:
        if 'flat_stove' not in name:
            continue
        addr = live.sim.model.get_joint_qpos_addr(name)
        if not isinstance(addr, (int, np.integer)):
            continue
        lo, hi = live.sim.model.jnt_range[live.sim.model.joint_name2id(name)]
        for value in np.linspace(lo, hi, 11):
            live.sim.data.qpos[:] = baseline
            live.sim.data.qpos[addr] = value
            live.sim.forward()
            live._post_process()
            if all(bool(live._eval_predicate(p)) for p in goal):
                return
    raise ValueError('could not turn stove on')


def child_tests(out):
    import _reuse_readbuf  # noqa: F401
    import _gc_at_reset  # noqa: F401
    import numpy as np
    from lerobot.envs import libero as module
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    filler = read_filler()
    check_strings(filler)
    root = vanilla_root()
    report = {'passed': False, 'caps': {}, 'gc_at_reset': os.environ['LEROBOT_GC_AT_RESET']}
    action = np.array([0, 0, 0, 0, 0, 0, -1.0])
    for name, limit in LIMITS.items():
        suite = module._get_suite(name)
        attempt = Attempt(out / name)
        _, undo = patch_class(module.LiberoEnv, attempt, 'selftest', name, 'pinselftest',
            0, filler, root, tuple(suite.get_task(i).language for i in range(10)), {'n_action_steps': 25})
        env = None
        try:
            env = module.LiberoEnv(suite, 0, name)
            env.reset(seed=0)
            env._pinned.seen(env.task_description)
            require(env._pinned.current['pin_exact'], 'self-test pin mismatch')
            for step in range(limit):
                result = env.step(action)
                require(not result[4]['is_success'], 'fixed-action cap episode unexpectedly succeeded')
                require(len(attempt.records) == int(step == limit - 1), 'cap finalised more than once/early')
            env._pinned.assert_closed(1)
            require(attempt.records[0]['steps'] == limit, 'wrong suite cap')
            attempt.publish()
            published = json.loads(attempt.pointer.read_text())
            records = [json.loads(line) for line in (attempt.directory / published['attempt_file']).read_text().splitlines()]
            require(len(records) == 1 and records[0]['steps'] == limit, 'final episode publication failed')
            try:
                env.step(action)
            except ValueError as exc:
                require('outside active rollout' in str(exc), 'unexpected post-cap error')
            else:
                raise ValueError('action beyond suite cap accepted')
            report['caps'][name] = {'steps': limit, 'records': 1, 'pin_exact': True, 'published': True}
        finally:
            if env is not None:
                env.close()
            if not attempt.file.closed:
                attempt.abort()
            undo()
    suite = module._get_suite('libero_goal')
    attempt = Attempt(out / 'success_reset')
    _, undo = patch_class(module.LiberoEnv, attempt, 'selftest', 'libero_goal', 'pinselftest',
        7, filler, root, tuple(suite.get_task(i).language for i in range(10)), {'n_action_steps': 25})
    env = None
    try:
        env = module.LiberoEnv(suite, 7, 'libero_goal')
        goal = robosuite_parse_problem(env._task_bddl_file)['goal_state']
        for seed in range(2):
            env.reset(seed=seed)
            rec = env._pinned
            require(rec.current['counter_before_pin'] == (0 if seed == 0 else seed + 1),
                    'success reset counter mismatch')
            rec.seen(env.task_description)
            force_stove_on(env._env.env, goal)
            result = env.step(action)
            require(bool(result[4]['is_success']), 'forced stove success did not survive action')
            require(len(attempt.records) == seed + 1 and attempt.records[-1]['steps'] == 1,
                    'success did not finalise exactly once')
        rec.assert_closed(2)
        attempt.publish()
        report['success_reset'] = {'states': [r['state'] for r in attempt.records],
                                  'counters': [r['counter_before_pin'] for r in attempt.records],
                                  'steps': [r['steps'] for r in attempt.records]}
    finally:
        if env is not None:
            env.close()
        if not attempt.file.closed:
            attempt.abort()
        undo()
    report['retry'] = retry_test(out / 'retry')
    report['passed'] = True
    return report


def run(out, child=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / 'pinned_selftest.json'
    report_path.unlink(missing_ok=True)
    if child:
        try:
            report = child_tests(out)
        except BaseException:
            report = {'passed': False, 'error': traceback.format_exc()}
            atomic_json(report_path, report)
            raise
        atomic_json(report_path, report)
        return 0
    reports = []
    # Unique subdirectories preserve failed GPU attempts across route retries.
    stamp = '%d-%d' % (os.getpid(), time.time_ns())
    for gc_mode in ('1', '0'):
        directory = out / ('selftest-' + stamp + '-gc' + gc_mode)
        directory.mkdir()
        env = dict(os.environ, LEROBOT_GC_AT_RESET=gc_mode, LEROBOT_GC_MODE='')
        with (directory / 'child.log').open('w') as log:
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('eval_pinned.py')),
                                     '--selftest', '--selftest-child', '--output_dir=' + str(directory)],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
        path = directory / 'pinned_selftest.json'
        reports.append({'gc_at_reset': gc_mode, 'returncode': result.returncode,
                        'directory': str(directory),
                        'report': json.loads(path.read_text()) if path.exists() else
                                  {'passed': False, 'error': 'child exited without report'}})
    passed = all(r['returncode'] == 0 and r['report']['passed'] for r in reports)
    atomic_json(report_path, {'passed': passed, 'children': reports})
    print('PINNED_SELFTEST ' + str(report_path) + ' passed=' + str(passed), flush=True)
    return 0 if passed else 1
