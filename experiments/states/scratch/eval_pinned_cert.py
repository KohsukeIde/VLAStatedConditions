#!/usr/bin/env python3
"""Pin the unmodified LeRobot 0.5.2 evaluation route to shifted Object bank rows."""
import argparse
import dataclasses
import functools
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import re
import socket
import sys
import time

from pin_cert_common import (CAP, POINTER, atomic_json, cli_values, digest, eval_dir,
                             file_record, require, validate_item)


class Attempt:
    def __init__(self, directory, item=None, attempt_id=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.pointer = self.directory / POINTER
        self.pointer.unlink(missing_ok=True)
        self.id = attempt_id or '%d-%d' % (os.getpid(), time.time_ns())
        require(re.fullmatch(r'\d+-\d+', self.id), 'invalid attempt id')
        self.path = self.directory / ('pinned_episodes.attempt-' + self.id + '.jsonl')
        self.file = self.path.open('x')
        self.records = []
        self.started = time.time()
        self.item = item

    def write(self, record):
        require(not self.file.closed, 'attempt already closed')
        record = dict(record, attempt_id=self.id)
        self.file.write(json.dumps(record, allow_nan=False) + '\n')
        self.file.flush()
        self.records.append(record)

    def abort(self):
        self.file.close()

    def publish(self, **extra):
        require(not self.file.closed, 'attempt already closed')
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()
        payload = dict(attempt_id=self.id, attempt_file=self.path.name,
                       started_at=self.started, finished_at=time.time(), **extra)
        if self.item is not None:
            payload.update(work_item_id=self.item['id'], work_item_sha256=digest(self.item))
        atomic_json(self.pointer, payload)


class EpisodeRecorder:
    def __init__(self, sink, item, metadata):
        self.sink, self.item, self.metadata = sink, item, metadata
        self.next_episode = 0
        self.current = None
        self.recording = False
        self.pin_expected = None
        self.pin_calls = 0

    def begin(self, seed, counter):
        require(self.current is None, 'open episode at seeded reset')
        e = seed - self.item['seed']
        require(type(seed) is int and e == self.next_episode and 0 <= e < self.item['n_episodes'],
                'seeded resets must be sequential start_seed + episode')
        require(type(self.metadata['n_action_steps']) is int, 'loaded horizon missing')
        self.current = dict(work_item_id=self.item['id'], campaign=self.item['campaign'],
            policy=self.item['policy_label'], policy_label=self.item['policy_label'], task=self.item['task'],
            dx=self.item['dx'], dy=self.item['dy'], seed=self.item['seed'], passed_seed=seed,
            episode=e, bank_state=e, pin_exact=False, counter_before_pin=int(counter),
            success=False, steps=0, finalise_count=0)
        self.started = time.perf_counter()
        self.pin_expected, self.pin_calls = e, 0

    def verify_pin(self, actual, expected):
        import numpy as np
        self.pin_calls += 1
        require(self.pin_calls == 1 and np.array_equal(actual, expected),
                'set_init_state input differs from exact shifted bank row')
        self.current['pin_exact'] = True

    def settled(self):
        require(self.pin_calls == 1 and self.current['pin_exact'], 'pin not verified')
        self.pin_expected = None
        self.recording = True

    def action(self):
        if self.recording:
            require(self.current is not None and self.current['steps'] < CAP, 'action beyond cap')
            self.current['steps'] += 1

    def finish_step(self, success, terminated=False, truncated=False):
        r = self.current
        require(r is not None, 'step without open episode')
        require(not (terminated or truncated) or success or r['steps'] == CAP,
                'unexpected early termination without success')
        if success or r['steps'] == CAP:
            require(1 <= r['steps'] <= CAP, 'invalid final action count')
            r.update(success=bool(success), elapsed_s=time.perf_counter() - self.started, finalise_count=1)
            self.sink.write(r)
            self.current, self.recording = None, False
            self.next_episode += 1

    def assert_closed(self, expected=None):
        require(self.current is None, 'open episode at rollout exit')
        if expected is not None:
            require(self.next_episode == expected, 'incorrect completed episode count')


def patch_class(cls, sink, item, metadata):
    original_init, original_reset, original_step, original_ensure = cls.__init__, cls.reset, cls.step, cls._ensure_env
    sig = inspect.signature(original_init)
    instances = []

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        p = bound.arguments
        require(p['task_suite_name'] == 'libero_object' and p['task_id'] == item['task'] and p['n_envs'] == 1,
                'unexpected suite/task/vector size')
        require(not instances, 'multiple environments in single-task process')
        original_init(self, *args, **kwargs)
        require(self.init_states and self._init_states is not None and len(self._init_states) == 50,
                '50 enabled bank states required')
        require(not self.is_libero_plus and self._max_episode_steps == CAP and self._reset_stride == 1,
                'incorrect benchmark mode, cap or reset stride')
        require(self.control_mode == item['expected']['control_mode'], 'loaded control mode mismatch')
        metadata.update(control_mode=self.control_mode, instruction=self.task_description)
        self._pinned = EpisodeRecorder(sink, item, metadata)
        instances.append(self)

    def ensure(self):
        original_ensure(self)
        env = self._env
        if getattr(env, '_pin_cert_hooked', False):
            return
        step, set_state = env.step, env.set_init_state

        def underlying_step(*args, **kwargs):
            result = step(*args, **kwargs)
            self._pinned.action()
            return result

        def pin(state, *args, **kwargs):
            if self._pinned.pin_expected is not None:
                self._pinned.verify_pin(state, self._init_states[self._pinned.pin_expected])
            return set_state(state, *args, **kwargs)

        env.step, env.set_init_state, env._pin_cert_hooked = underlying_step, pin, True

    def reset(self, seed=None, **kwargs):
        rec = self._pinned
        was_recording = rec.recording
        rec.recording = False
        if seed is not None:
            rec.begin(seed, self.init_state_id)
            self.init_state_id = seed - item['seed']
        try:
            result = original_reset(self, seed=seed, **kwargs)
            if seed is not None:
                rec.settled()
            return result
        finally:
            if seed is None:
                rec.recording = was_recording

    def step(self, action):
        require(self._pinned.recording, 'step outside active rollout')
        before = self._pinned.current['steps']
        result = original_step(self, action)
        require(self._pinned.current['steps'] == before + 1, 'expected one underlying control action')
        self._pinned.finish_step(bool(result[4]['is_success']), bool(result[2]), bool(result[3]))
        return result

    cls.__init__, cls.reset, cls.step, cls._ensure_env = init, reset, step, ensure

    def undo():
        cls.__init__, cls.reset, cls.step, cls._ensure_env = original_init, original_reset, original_step, original_ensure
    return instances, undo


def normalize_dtype(value):
    return None if value is None else str(value).removeprefix('torch.')


def resolved_expected(item, checkpoint, policy_config):
    expected = dict(item['expected'])
    if expected['n_action_steps'] == 'checkpoint_default':
        expected['n_action_steps'] = checkpoint['n_action_steps']
    if expected['dtype'] == 'checkpoint_default':
        if 'dtype' in checkpoint:
            expected['dtype'] = checkpoint['dtype']
        else:
            fields = {f.name: f for f in dataclasses.fields(policy_config)} if dataclasses.is_dataclass(policy_config) else {}
            field = fields.get('dtype')
            require(field is None or field.default is not dataclasses.MISSING,
                    'dtype absent from checkpoint and no declared config default')
            expected['dtype'] = field.default if field else None
    expected['dtype'] = normalize_dtype(expected['dtype'])
    return expected


def wrap_make_policy(original, item, metadata, checkpoint, persist):
    sig = inspect.signature(original)

    @functools.wraps(original)
    def make_policy(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        require(Path(bound.arguments['cfg'].pretrained_path).resolve() == Path(metadata['policy_path']),
                'loaded checkpoint path mismatch')
        policy = original(*args, **kwargs)
        expected = resolved_expected(item, checkpoint, policy.config)
        actual = dict(dtype=normalize_dtype(getattr(policy.config, 'dtype', None)),
                      n_action_steps=policy.config.n_action_steps,
                      rename_map=bound.arguments.get('rename_map') or {}, control_mode=metadata['control_mode'])
        require(actual == expected, 'loaded arguments disagree: expected=%r actual=%r' % (expected, actual))
        metadata.update(actual, effective_dtype=actual['dtype'], resolved_expected=expected,
                        loaded_argument_check=True, chunk_size=getattr(policy.config, 'chunk_size', None),
                        parameter_dtypes=sorted({str(p.dtype) for p in policy.parameters()}))
        persist()
        return policy
    return make_policy


def wrap_rollout(original):
    sig = inspect.signature(original)

    @functools.wraps(original)
    def rollout(*args, **kwargs):
        import gymnasium as gym
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        env = bound.arguments['env']
        require(isinstance(env, gym.vector.SyncVectorEnv) and env.num_envs == 1, 'sync singleton required')
        leaf = env.envs[0].unwrapped
        require(hasattr(leaf, '_pinned'), 'unpatched environment')
        result = original(*args, **kwargs)
        leaf._pinned.assert_closed()
        return result
    return rollout


def run(item, attempt_id=None):
    out = eval_dir(Path.cwd(), item)
    attempt = Attempt(out, item, attempt_id)  # Invalidate before CLI validation or expensive imports.
    try:
        validate_item(item)
        require(not os.environ.get('LEROBOT_FORCE_ASYNC'), 'async override refused')
        require(not any(name in sys.modules for name in ('_reuse_readbuf', '_gc_at_reset')), 'rendering shim of another route imported')
        require(all(os.environ.get(k) == str(v) for k, v in item['env'].items()), 'runtime environment mismatch')
        from lerobot.envs import libero as module
        from lerobot.scripts import lerobot_eval
        from lerobot.envs import configs, factory, utils
        require(importlib.metadata.version('lerobot') == '0.5.2', 'requires deployed LeRobot 0.5.2')
        require(module.TASK_SUITE_MAX_STEPS['libero_object'] == CAP, 'Object cap changed')
        checkpoint_path = Path(item['policy_path']).resolve()
        checkpoint = json.loads((checkpoint_path / 'config.json').read_text())
        metadata = dict(attempt_id=attempt.id, work_item_id=item['id'], work_item=item,
            work_item_sha256=digest(item), campaign=item['campaign'], row_label=item['policy_label'],
            policy_path=str(checkpoint_path), task=item['task'], dx=item['dx'], dy=item['dy'],
            start_seed=item['seed'], NACT=item['nact'], argv=item['argv'], env=dict(item['env']),
            rs_env={k: v for k, v in os.environ.items() if k.startswith('RS_')},
            checkpoint_config=file_record(checkpoint_path / 'config.json'),
            lerobot_files={m.__name__: file_record(m.__file__) for m in (module, lerobot_eval, configs, factory, utils)},
            process=dict(pid=os.getpid(), ppid=os.getppid(), host=socket.gethostname(), executable=sys.executable,
                python=platform.python_version(), cwd=str(Path.cwd()), started_at=attempt.started,
                command=sys.argv, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                environment={k: os.environ.get(k) for k in ('HF_HOME', 'HF_HUB_OFFLINE', 'MUJOCO_GL', 'MUJOCO_EGL_DEVICE_ID',
                    'TORCHDYNAMO_DISABLE', 'TORCHINDUCTOR_DISABLE', 'ROBOSUITE_LOG_FILE')}))
        meta_path = out / ('pinned_config.attempt-' + attempt.id + '.json')

        def persist():
            atomic_json(meta_path, metadata)
            print('PIN_CERT_CONFIG ' + json.dumps(metadata, allow_nan=False), flush=True)

        persist()
        instances, _ = patch_class(module.LiberoEnv, attempt, item, metadata)
        make_env = lerobot_eval.make_env

        @functools.wraps(make_env)
        def guarded_make_env(*args, **kwargs):
            require(kwargs.get('n_envs') == 1, 'effective batch mismatch')
            result = make_env(*args, **kwargs)
            require(set(result) == {'libero_object'} and set(result['libero_object']) == {item['task']},
                    'effective task mismatch')
            import gymnasium as gym
            require(isinstance(result['libero_object'][item['task']], gym.vector.SyncVectorEnv), 'async env refused')
            persist()
            return result

        lerobot_eval.make_env = guarded_make_env
        lerobot_eval.make_policy = wrap_make_policy(lerobot_eval.make_policy, item, metadata, checkpoint, persist)
        lerobot_eval.rollout = wrap_rollout(lerobot_eval.rollout)
        sys.argv = [sys.argv[0]] + item['argv']
        lerobot_eval.main()
        require(len(instances) == 1, 'expected single environment')
        instances[0]._pinned.assert_closed(item['n_episodes'])
        require(metadata.get('loaded_argument_check') is True, 'missing loaded argument check')
        info = out / 'eval_info.json'
        require(info.is_file(), 'missing eval_info.json')
        metadata['eval_info'] = file_record(info)
        metadata['process']['returned_at'] = time.time()
        persist()
        attempt.publish(eval_info_sha256=metadata['eval_info']['sha256'])
    except BaseException:
        attempt.abort()
        raise
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-item', required=True, type=Path)
    parser.add_argument('--attempt-id')
    args = parser.parse_args()
    return run(json.loads(args.work_item.read_text()), args.attempt_id)


if __name__ == '__main__':
    sys.exit(main())
