"""Opt-in OFT replication hook, for the pinned upstream run_task/run_episode API.

Seeds Python random, NumPy, torch CPU and all CUDA RNGs immediately after env.reset,
using the same arithmetic as LeRobot's _instance_seed.py. It does not reseed simulator
reset or alter the benchmark initial state. Record actual instance IDs, never proxy IDs.
"""
import functools
import inspect
import json
from pathlib import Path
import random


def install(module, base_seed, directory):
    import numpy as np
    import torch
    records = []
    current = {}
    task_fn, episode_fn, log_fn = module.run_task, module.run_episode, module.log_message
    task_sig, episode_sig = inspect.signature(task_fn), inspect.signature(episode_fn)
    for signature, required in ((task_sig, ('cfg', 'task_suite', 'task_id')),
                                (episode_sig, ('cfg', 'env', 'task_description'))):
        if not set(required) <= set(signature.parameters):
            raise ValueError('OFT upstream API changed; paired seeding hook cannot be installed')

    @functools.wraps(task_fn)
    def task(*args, **kwargs):
        bound = task_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        cfg = bound.arguments['cfg']
        if cfg.num_trials_per_task != 1 or cfg.initial_states_path != 'DEFAULT':
            raise ValueError('paired OFT requires one trial and default initial states')
        suite = bound.arguments['task_suite']
        current.update(instance=suite._ids[bound.arguments['task_id']], episode=0)
        return task_fn(*args, **kwargs)

    @functools.wraps(episode_fn)
    def episode(*args, **kwargs):
        bound = episode_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        env = bound.arguments['env']
        tid, ep = current['instance'], current['episode']
        seed = (base_seed * 1000003 + tid * 7919 + ep) % (2**31 - 1)
        reset = env.reset
        calls = 0

        def seeded_reset(*a, **kw):
            nonlocal calls
            result = reset(*a, **kw)
            calls += 1
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            print(f'INSTANCE_SEED task_id={tid} episode={ep} seed={seed}', flush=True)
            return result

        env.reset = seeded_reset
        try:
            success, images = episode_fn(*args, **kwargs)
        finally:
            env.reset = reset
        if calls != 1 or not isinstance(success, (bool, np.bool_)):
            raise ValueError('OFT episode must reset once and return a boolean outcome')
        records.append(dict(task_id=tid, metrics=dict(successes=[bool(success)]),
                            instruction=bound.arguments['task_description'], seed=seed,
                            replicate_seed=base_seed, episode=ep))
        current['episode'] += 1
        return success, images

    def log(message, *args, **kwargs):
        # Upstream otherwise converts rollout exceptions to failures. Refuse that here only.
        if str(message).startswith('Episode error:'):
            raise RuntimeError(message)
        return log_fn(message, *args, **kwargs)

    module.run_task, module.run_episode, module.log_message = task, episode, log

    def publish(ids):
        if [r['task_id'] for r in records] != ids:
            raise ValueError('OFT final outcomes do not match the requested instance slice')
        directory_path = Path(directory)
        directory_path.mkdir(parents=True, exist_ok=True)
        temp = directory_path / 'eval_info.json.tmp'
        temp.write_text(json.dumps(dict(per_task=records), indent=2) + '\n')
        temp.replace(directory_path / 'eval_info.json')
    return publish
