"""GPU/EGL tests called by eval_goal_instruction.py; never loads a policy."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from eval_goal_instruction import (Attempt, LANGUAGES, atomic_json, check_strings,
    evaluate_goals, goal_definitions, patch_class, read_filler, require, vanilla_root)


def retry_test(directory):
    directory = Path(directory)
    first = Attempt(directory)
    first.write({'diagnostic': 'first'})
    first.publish()
    code = ('from eval_goal_instruction import Attempt; import os,signal,sys; '
            'a=Attempt(sys.argv[1]); a.write({"diagnostic":"killed"}); '
            'os.kill(os.getpid(), signal.SIGKILL)')
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parent) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    result = subprocess.run([sys.executable, '-c', code, str(directory)], env=env)
    require(result.returncode == -signal.SIGKILL, 'retry child was not killed')
    require(not first.pointer.exists(), 'stale pointer survived killed replacement')
    from aggregate_goal_instruction import load_cell
    try:
        load_cell(directory, 'pi05', 'orig', 0, 2)
    except (ValueError, OSError) as exc:
        require('goal_episodes.final.json' in str(exc), 'aggregator did not reject missing pointer')
    else:
        raise ValueError('aggregator accepted interrupted attempt')
    third = Attempt(directory)
    third.write({'diagnostic': 'third'})
    third.publish()
    pointer = json.loads(third.pointer.read_text())
    require(pointer['attempt_id'] == third.id and pointer['attempt_file'] == third.path.name,
            'pointer did not select third attempt')
    require(len(list(directory.glob('goal_episodes.attempt-*.jsonl'))) == 3,
            'diagnostic attempts were lost')
    return {'attempts': 3, 'killed_returncode': result.returncode, 'final_attempt': third.id}


def find_joint_setting(live, goals, index, desired):
    """Find a real scalar joint setting by predicate, independent of XML joint spelling."""
    import numpy as np
    prefix = 'wooden_cabinet' if index == 0 else 'flat_stove'
    original = live.sim.data.qpos.copy()
    candidates = []
    for name in live.sim.model.joint_names:
        if prefix not in name:
            continue
        addr = live.sim.model.get_joint_qpos_addr(name)
        if not isinstance(addr, (int, np.integer)):
            continue
        jid = live.sim.model.joint_name2id(name)
        lo, hi = live.sim.model.jnt_range[jid]
        for value in np.linspace(lo, hi, 11):
            candidates.append((name, int(addr), float(value)))
    require(bool(candidates), 'no scalar joint found for ' + prefix)
    for name, addr, value in candidates:
        live.sim.data.qpos[:] = original
        live.sim.data.qpos[addr] = value
        live.sim.forward()
        live._post_process()
        if evaluate_goals(live, goals)[index] == desired:
            return {'joint': name, 'address': addr, 'value': value, 'goal': index, 'truth': desired}
    live.sim.data.qpos[:] = original
    live.sim.forward()
    raise ValueError('could not set predicate %d to %s' % (index, desired))


def snapshot(live, obs, stove):
    import numpy as np
    cameras = {k: np.array(v, copy=True) for k, v in obs.items() if k.endswith('_image')}
    require(len(cameras) >= 2, 'missing rendered cameras')
    # Render again after cross-goal evaluation, so immediate visual changes cannot hide.
    rendered = {name: np.array(live.sim.render(camera_name=name, width=64, height=64), copy=True)
                for name in ('agentview', 'robot0_eye_in_hand')}
    return (live.sim.data.qpos.copy(), live.sim.data.qvel.copy(),
            copy.deepcopy(live.get_object(stove).object_properties['vis_site_names']),
            cameras, rendered, live.sim.model.site_rgba.copy())


def equal_snapshot(a, b):
    import numpy as np
    require(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), 'qpos/qvel interference')
    require(a[2] == b[2], 'burner flag interference')
    for x, y in zip(a[3:5], b[3:5]):
        require(x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x),
                'rendered camera interference')
    require(np.array_equal(a[5], b[5]), 'visual site interference')


def child_tests(out):
    # These must precede captures of LiberoEnv methods, including in self-test processes.
    import _reuse_readbuf  # noqa: F401
    import _gc_at_reset  # noqa: F401
    import numpy as np
    from lerobot.envs import libero as module
    filler = read_filler()
    check_strings(filler)
    suite = module._get_suite('libero_goal')
    root = vanilla_root()
    goals = goal_definitions(suite, root)
    report = {'gc_at_reset': os.environ['LEROBOT_GC_AT_RESET'], 'strings': True,
              'start_flags': [], 'predicate_flips': []}
    # No patches needed for this diagnostic matrix; seeded state zero settles normally.
    for task in range(10):
        env = module.LiberoEnv(suite, task, 'libero_goal')
        try:
            env.reset(seed=0)
            flags = evaluate_goals(env._env.env, goals)
            report['start_flags'].append(flags)
            print('GOAL_SELFTEST start task=%d flags=%s' % (task, flags), flush=True)
            atomic_json(out / 'progress.json', report)
            require(not any(flags), 'true-at-start goal on task %d: %s' % (task, flags))
            if task == 0:
                live = env._env.env
                baseline = live.sim.data.qpos.copy()
                for index in (0, 7):
                    for desired in (True, False):
                        setting = find_joint_setting(live, goals, index, desired)
                        require(evaluate_goals(live, goals)[index] == desired, 'predicate flip failed')
                        report['predicate_flips'].append(setting)
                    live.sim.data.qpos[:] = baseline
                    live.sim.forward()
                    live._post_process()
                traces = []
                for observe in (False, True):
                    env.init_state_id = 0
                    env.reset(seed=0)
                    trace = []
                    for k in range(12):
                        action = np.array([0.002 * (1 if k % 2 else -1), 0, 0, 0, 0, 0, -1])
                        obs, _, _, _ = env._env.step(action)
                        if observe:
                            evaluate_goals(live, goals)
                        trace.append(snapshot(live, obs, goals[7][0][1]))
                    traces.append(trace)
                for a, b in zip(*traces):
                    equal_snapshot(a, b)
                report['noninterference'] = {'steps': 12, 'exact': True, 'cameras': 2}
        finally:
            env.close()

    # Real patched LiberoEnv reset/step: four success transitions, then the final cutoff episode.
    attempt = Attempt(out / 'lifecycle')
    instances, undo = patch_class(module.LiberoEnv, attempt, 'selftest', 'orig', 7,
                                  filler, goals, root)
    env = None
    try:
        env = module.LiberoEnv(suite, 7, 'libero_goal')
        for seed in range(4):
            env.reset(seed=seed)
            rec = env._goal
            require(rec.current['pin_exact'], 'pin mismatch')
            require(rec.current['counter_before_pin'] == (0 if seed == 0 else seed + 1),
                    'success reset did not increment the counter as expected')
            rec.seen(env.task_description)
            find_joint_setting(env._env.env, goals, 7, True)
            result = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
            require(bool(result[4]['is_success']), 'forced goal did not survive real control step')
            require(len(attempt.records) == seed + 1 and attempt.records[-1]['steps'] == 1,
                    'success did not finalise exactly once')
            require(attempt.records[-1]['hit'][7], 'terminal goal flags lost at internal reset')
        env.reset(seed=4)
        env._goal.seen(env.task_description)
        require(not evaluate_goals(env._env.env, goals)[7], 'cutoff episode started successful')
        for step in range(300):
            result = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
            require(not result[4]['is_success'], 'fixed-action cutoff unexpectedly succeeded')
            require(len(attempt.records) == (5 if step == 299 else 4), 'cutoff finalisation count')
        env._goal.assert_closed(5)
        require(attempt.records[-1]['steps'] == 300, 'final episode did not reach 300')
        attempt.publish()
        report['lifecycle'] = {'success_episodes': 4, 'cutoff_episodes': 1,
                               'pinned_states': [r['state'] for r in attempt.records],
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
    report_path = out / 'goal_selftest.json'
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
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('eval_goal_instruction.py')),
                                     '--selftest', '--selftest-child', '--output_dir=' + str(directory)],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
        path = directory / 'goal_selftest.json'
        reports.append({'gc_at_reset': gc_mode, 'returncode': result.returncode,
                        'directory': str(directory),
                        'report': json.loads(path.read_text()) if path.exists() else
                                  {'passed': False, 'error': 'child exited without report'}})
    passed = all(r['returncode'] == 0 and r['report']['passed'] for r in reports)
    atomic_json(report_path, {'passed': passed, 'children': reports})
    print('GOAL_SELFTEST ' + str(report_path) + ' passed=' + str(passed), flush=True)
    return 0 if passed else 1
