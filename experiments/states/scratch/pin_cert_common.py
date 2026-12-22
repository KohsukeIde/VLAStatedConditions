"""Compute-only replay contracts, usable without GPU packages (Python 3.9+)."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

CAP = 280
POINTER = 'pinned_episodes.final.json'
RS_KEYS = ('RS_DX', 'RS_DY', 'RS_TASK', 'RS_IDX')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def file_record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256(path)}


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp-%d-%d' % (os.getpid(), time.time_ns()))
    with temp.open('x') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(temp), str(path))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def eval_dir(root, item):
    path = Path(item['output_dir'])
    require(not path.is_absolute() and '..' not in path.parts and
            path.parts[:2] == ('outputs', 'eval'), 'unsafe evaluation output path')
    return Path(root) / path


def campaign_tag(item):
    """The campaign name an evaluation belongs to: its run group without the pin_ prefix."""
    campaign = item['campaign']
    require(campaign.startswith('pin_') and len(campaign) > 4, 'production campaign must start with pin_')
    return campaign[len('pin_'):]


def command(item):
    """The evaluator argument vector that a work item's fields define."""
    args = ['--policy.path=' + item['policy_path'], '--policy.device=cuda']
    if item['nact'] is not None:
        args.append('--policy.n_action_steps=' + str(item['nact']))
    if item.get('dtype_arg'):
        args.append('--policy.dtype=' + item['dtype_arg'])
    if item['expected']['rename_map']:
        args.append('--rename_map=' + json.dumps(item['expected']['rename_map'], separators=(',', ':')))
    if item['expected']['control_mode'] == 'absolute':
        args.append('--env.control_mode=absolute')
    args.extend(['--env.type=libero', '--env.task=libero_object', '--env.task_ids=[%d]' % item['task'],
                 '--eval.n_episodes=' + str(item['n_episodes']), '--eval.batch_size=1',
                 '--seed=' + str(item['seed']), '--output_dir=' + item['output_dir']])
    return args


def cli_values(argv):
    result = {}
    it = iter(argv)
    for word in it:
        require(word.startswith('--'), 'unexpected positional evaluator argument')
        key, sep, value = word[2:].partition('=')
        if not sep:
            value = next(it)
        require(key not in result, 'duplicate evaluator argument: ' + key)
        result[key] = value
    return result


def validate_item(item):
    require(isinstance(item['id'], str) and item['id'], 'missing work-item id')
    require(re.fullmatch(r'(?:pin_|pinsmoke_)[A-Za-z0-9_.-]+', item['campaign']), 'invalid campaign')
    require(type(item['task']) is int and item['task'] in range(10), 'invalid task')
    require(type(item['seed']) is int and 0 <= item['seed'], 'invalid start seed')
    n = item['n_episodes']
    require(type(n) is int and (1 <= n <= 50 if item['campaign'].startswith('pinsmoke_') else n == 20),
            'invalid episode population')
    require(all(math.isfinite(float(item[k])) for k in ('dx', 'dy')), 'nonfinite shift')
    values = cli_values(item['argv'])
    expected = {'policy.path': item['policy_path'], 'policy.device': 'cuda', 'env.type': 'libero',
                'env.task': 'libero_object', 'env.task_ids': '[%d]' % item['task'],
                'eval.n_episodes': str(n), 'eval.batch_size': '1', 'seed': str(item['seed']),
                'output_dir': item['output_dir']}
    require(all(values.get(k) == v for k, v in expected.items()), 'CLI/work-item disagreement')
    require(values.get('eval.use_async_envs', 'false').lower() == 'false', 'async not supported')
    require(values.get('policy.n_action_steps') == (str(item['nact']) if item['nact'] else None),
            'NACT/CLI mismatch')
    require(json.loads(values.get('rename_map', '{}')) == item['expected']['rename_map'], 'rename CLI mismatch')
    require(values.get('env.control_mode', 'relative') == item['expected']['control_mode'], 'control CLI mismatch')
    if 'policy.dtype' in values:
        require(values['policy.dtype'] == item['expected']['dtype'], 'dtype CLI mismatch')
    require(item['argv'] == command(item), 'argument vector is not the one the work item defines')
    for k, v in {'RS_DX': item['dx'], 'RS_DY': item['dy'], 'RS_TASK': str(item['task']), 'RS_IDX': '10'}.items():
        require(str(item['env'][k]) == str(v), 'RS env/work-item mismatch: ' + k)
    eval_dir('.', item)
    return values
