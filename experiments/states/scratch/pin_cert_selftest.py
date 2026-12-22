#!/usr/bin/env python3
"""Policy-free environment and rendering gate for the pinned replay (no checkpoint is loaded)."""
import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from eval_pinned_cert import Attempt, atomic_json, patch_class, require


START_SEEDS = (0, 1, 2, 9)
REPORT_NAME = 'pin_cert_selftest.json'


@contextmanager
def shift_environment(dx, dy, task=0):
    """Set all shift inputs together, then restore the caller's environment."""
    values = {'RS_DX': str(dx), 'RS_DY': str(dy), 'RS_TASK': str(task), 'RS_IDX': '10'}
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def verify_shift(standard, shifted, dx, dy):
    """The loader must add exactly once to columns 10 and 11, and nowhere else."""
    import numpy as np
    standard, shifted = np.asarray(standard), np.asarray(shifted)
    require(standard.ndim == 2 and standard.shape[0] == 50 and standard.shape[1] > 11,
            'standard bank must have 50 rows and at least 12 columns')
    require(standard.shape == shifted.shape, 'shift changed bank dimensions')
    expected = standard.copy()
    expected[:, 10] += dx
    expected[:, 11] += dy
    require(np.array_equal(shifted, expected),
            'translated bank differs from one addition to columns 10 and 11')
    other_columns = [index for index in range(standard.shape[1]) if index not in (10, 11)]
    require(np.array_equal(standard[:, other_columns], shifted[:, other_columns]),
            'shift modified a non-position column')
    return {'rows': int(standard.shape[0]), 'columns': int(standard.shape[1]),
            'changed_columns': [10, 11], 'dx': dx, 'dy': dy, 'exact': True}


def item_for(start_seed, episodes=20, label='seeded'):
    return {'id': 'selftest-%s-%d' % (label, start_seed), 'group': 'SELFTEST',
            'campaign': 'pin_cert_selftest', 'policy': 'selftest', 'policy_label': 'selftest',
            'task': 0, 'dx': 0.04, 'dy': -0.08, 'seed': start_seed,
            'n_episodes': episodes,
            'expected': {'control_mode': 'relative', 'n_action_steps': 50,
                         'rename_map': {}, 'dtype': None}}


def published_records(attempt):
    pointer = json.loads(attempt.pointer.read_text())
    require(pointer['attempt_id'] == attempt.id, 'published pointer selected another attempt')
    require(pointer['attempt_file'] == attempt.path.name, 'published pointer selected another file')
    return [json.loads(line) for line in
            (attempt.directory / pointer['attempt_file']).read_text().splitlines()]


def retry_test(directory):
    """A SIGKILL replacement must invalidate its predecessor before any evaluation."""
    directory = Path(directory)
    first = Attempt(directory)
    first.write({'diagnostic': 'first'})
    first.publish()
    require(first.pointer.is_file(), 'first diagnostic attempt was not published')
    code = ('from eval_pinned_cert import Attempt; import os,signal,sys; '
            'a=Attempt(sys.argv[1]); a.write({"diagnostic":"killed"}); '
            'os.kill(os.getpid(),signal.SIGKILL)')
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parent) + os.pathsep +
               os.environ.get('PYTHONPATH', ''))
    killed = subprocess.run([sys.executable, '-c', code, str(directory)], env=env)
    require(killed.returncode == -signal.SIGKILL, 'diagnostic child was not SIGKILLed')
    require(not first.pointer.exists(), 'stale final pointer survived replacement SIGKILL')
    third = Attempt(directory)
    third.write({'diagnostic': 'third'})
    third.publish()
    records = published_records(third)
    require(len(records) == 1 and records[0]['diagnostic'] == 'third',
            'retry publication contained stale diagnostic records')
    files = sorted(directory.glob('pinned_episodes.attempt-*.jsonl'))
    require(len(files) == 3, 'diagnostic attempt files were lost')
    require(first.path.is_file(), 'first diagnostic artifact was overwritten')
    return {'attempts': 3, 'killed_returncode': killed.returncode,
            'stale_pointer_invalidated': True, 'final_attempt': third.id}


def seeded_reset_test(module, suite, directory, start_seed, shifted):
    """Exercise real LiberoEnv.step -> reset with a diagnostic success predicate."""
    import numpy as np
    item = item_for(start_seed)
    attempt = Attempt(directory, item)
    metadata = {'n_action_steps': 50}
    instances, undo = patch_class(module.LiberoEnv, attempt, item, metadata)
    env = None
    try:
        env = module.LiberoEnv(suite, 0, 'libero_object')
        require(len(instances) == 1, 'self-test constructed multiple environments')
        require(np.array_equal(env._init_states, shifted), 'environment bank is not the shifted bank')
        for episode in range(20):
            env.reset(seed=start_seed + episode)
            record = env._pinned.current
            require(record['episode'] == episode and record['bank_state'] == episode,
                    'start-seed offset did not select episode/bank row')
            require(record['pin_exact'], 'shifted set_init_state input was not exact')
            expected_counter = 0 if episode == 0 else episode + 1
            require(record['counter_before_pin'] == expected_counter,
                    'success-triggered reset did not advance the unpinned counter')
            require(record['steps'] == 0, 'settling actions counted as episode actions')
            # This hook is diagnostic only: the simulator step and LeRobot's own
            # success-triggered reset remain real. No task predicate is changed on disk.
            original_success = env._env.check_success
            env._env.check_success = lambda: True
            try:
                result = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
            finally:
                env._env.check_success = original_success
            require(bool(result[4]['is_success']), 'diagnostic success did not reach LiberoEnv.step')
            require(env.init_state_id == episode + 2, 'LiberoEnv did not perform the success reset')
            require(len(attempt.records) == episode + 1 and attempt.records[-1]['steps'] == 1,
                    'success or its reset finalised an episode more than once')
        env._pinned.assert_closed(20)
        attempt.publish()
        records = published_records(attempt)
        require([record['bank_state'] for record in records] == list(range(20)),
                'published seeded sequence omitted episode 19 or duplicated a state')
        require(all(record['pin_exact'] and record['success'] for record in records),
                'published seeded records lost exact pins or successes')
        return {'start_seed': start_seed, 'episodes': 20,
                'states': [record['bank_state'] for record in records],
                'counters': [record['counter_before_pin'] for record in records],
                'steps': [record['steps'] for record in records], 'published': True,
                'success_source': 'temporary underlying check_success diagnostic hook'}
    finally:
        if env is not None:
            env.close()
        if not attempt.file.closed:
            attempt.abort()
        undo()


def cap_test(module, suite, directory):
    """Run all 280 physical no-op actions, including publication of the last one."""
    import numpy as np
    item = item_for(9, episodes=1, label='cap')
    attempt = Attempt(directory, item)
    _, undo = patch_class(module.LiberoEnv, attempt, item, {'n_action_steps': 50})
    env = None
    try:
        env = module.LiberoEnv(suite, 0, 'libero_object')
        env.reset(seed=9)
        action = np.array([0, 0, 0, 0, 0, 0, -1.0])
        for step in range(280):
            result = env.step(action)
            require(not bool(result[4]['is_success']), 'fixed-action cap episode unexpectedly succeeded')
            require(len(attempt.records) == int(step == 279), 'cap finalised early or more than once')
        env._pinned.assert_closed(1)
        require(attempt.records[0]['steps'] == 280, 'cap did not count exactly 280 actions')
        try:
            env.step(action)
        except ValueError:
            pass
        else:
            raise ValueError('an action after the cap was accepted')
        require(len(attempt.records) == 1, 'post-cap call finalised a second record')
        attempt.publish()
        records = published_records(attempt)
        require(len(records) == 1 and records[0]['steps'] == 280 and
                records[0]['success'] is False and records[0]['bank_state'] == 0,
                'final cap episode was lost or changed at publication')
        return {'steps': 280, 'records': 1, 'success': False, 'published': True,
                'after_cap_rejected': True, 'n_action_steps': 50}
    finally:
        if env is not None:
            env.close()
        if not attempt.file.closed:
            attempt.abort()
        undo()


def child_tests(out):
    require('_reuse_readbuf' not in sys.modules and '_gc_at_reset' not in sys.modules,
            'rendering shims of another route are not part of this one')
    version = importlib.metadata.version('lerobot')
    require(version == '0.5.2', 'self-test must run LeRobot 0.5.2')
    from lerobot.envs import libero as module
    require(module.TASK_SUITE_MAX_STEPS['libero_object'] == 280, 'Object suite cap changed')
    suite = module._get_suite('libero_object')
    require(suite.n_tasks == 10, 'Object suite must contain ten tasks')
    with shift_environment(0, 0):
        standard = module.get_task_init_states(suite, 0)
    report = {'passed': False, 'lerobot_version': version,
              'interpreter': sys.executable, 'libero_module': module.__file__,
              'shim_imports': [], 'gc_mode_variants': False}
    with shift_environment(0.04, -0.08):
        shifted = module.get_task_init_states(suite, 0)
        report['shift'] = verify_shift(standard, shifted, 0.04, -0.08)
        report['seeded_resets'] = [seeded_reset_test(module, suite, out / ('seed-%d' % seed),
                                                  seed, shifted) for seed in START_SEEDS]
        report['cap'] = cap_test(module, suite, out / 'cap')
    report['retry'] = retry_test(out / 'retry')
    report['passed'] = True
    return report


def run(output_dir, child=False):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / REPORT_NAME
    report_path.unlink(missing_ok=True)
    if child:
        try:
            report = child_tests(out)
        except BaseException:
            atomic_json(report_path, {'passed': False, 'error': traceback.format_exc()})
            raise
        atomic_json(report_path, report)
        return 0
    directory = out / ('selftest-%d-%d' % (os.getpid(), time.time_ns()))
    directory.mkdir()
    with (directory / 'child.log').open('w') as log:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--child',
                                 '--output-dir', str(directory.resolve())],
                                stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
    path = directory / REPORT_NAME
    child_report = (json.loads(path.read_text()) if path.exists() else
                    {'passed': False, 'error': 'child exited without a report'})
    passed = result.returncode == 0 and child_report.get('passed') is True
    report = {'passed': passed, 'children': [{'returncode': result.returncode,
              'directory': str(directory), 'report': child_report}]}
    atomic_json(report_path, report)
    print('PIN_CERT_SELFTEST %s passed=%s' % (report_path, passed), flush=True)
    return 0 if passed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='outputs/eval/pin_cert_selftest')
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    return run(args.output_dir, child=args.child)


if __name__ == '__main__':
    sys.exit(main())
