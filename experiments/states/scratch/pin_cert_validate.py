#!/usr/bin/env python3
"""Validate compute artifacts and report completeness; no compatibility export."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

from pin_cert_common import (CAP, POINTER, digest, eval_dir, finite, read_jsonl,
                             require, sha256, validate_item)


def validate_eval(root, item, require_exit=True):
    validate_item(item)
    directory = eval_dir(root, item)
    pointer = json.loads((directory / POINTER).read_text())
    ident = pointer['attempt_id']
    require(isinstance(ident, str) and re.fullmatch(r'\d+-\d+', ident), 'invalid attempt id')
    require(pointer['attempt_file'] == 'pinned_episodes.attempt-' + ident + '.jsonl', 'invalid attempt pointer')
    require(pointer['work_item_id'] == item['id'] and pointer['work_item_sha256'] == digest(item), 'pointer work-item mismatch')
    require(all(finite(pointer[k]) for k in ('started_at', 'finished_at')) and
            pointer['finished_at'] >= pointer['started_at'], 'invalid attempt times')
    records = read_jsonl(directory / pointer['attempt_file'])
    meta = json.loads((directory / ('pinned_config.attempt-' + ident + '.json')).read_text())
    require(meta['attempt_id'] == ident and meta['work_item_id'] == item['id'], 'metadata identity mismatch')
    require(meta['work_item'] == item and meta['work_item_sha256'] == digest(item), 'argument record mismatch')
    require(meta['loaded_argument_check'] is True, 'loaded arguments not checked')
    expected = meta['resolved_expected']
    for key in ('dtype', 'rename_map', 'control_mode', 'n_action_steps'):
        require(meta[key] == expected[key], 'loaded argument mismatch: ' + key)
        if item['expected'][key] != 'checkpoint_default':
            require(expected[key] == item['expected'][key], 'expected argument mismatch: ' + key)
    require(type(meta['n_action_steps']) is int and meta['n_action_steps'] > 0, 'invalid loaded NACT')
    require(meta['effective_dtype'] == meta['dtype'], 'effective dtype disagreement')
    require(meta['env'] == item['env'] and meta['argv'] == item['argv'], 'recorded CLI/environment mismatch')
    require(all(meta['rs_env'].get(k) == str(v) for k, v in item['env'].items() if k.startswith('RS_')),
            'recorded RS environment mismatch')
    require(Path(meta['policy_path']).resolve() == (Path(root) / item['policy_path']).resolve(), 'checkpoint path mismatch')
    require(Path(meta['checkpoint_config']['path']).resolve() == (Path(meta['policy_path']) / 'config.json').resolve(),
            'checkpoint config path mismatch')
    assets = [meta['checkpoint_config']] + list(meta['lerobot_files'].values())
    require(set(meta['lerobot_files']) == {'lerobot.envs.libero', 'lerobot.scripts.lerobot_eval',
            'lerobot.envs.configs', 'lerobot.envs.factory', 'lerobot.envs.utils'}, 'missing LeRobot source hashes')
    for asset in assets:
        require(re.fullmatch('[0-9a-f]{64}', asset['sha256']) and Path(asset['path']).is_absolute(), 'invalid source hash')
        require(sha256(asset['path']) == asset['sha256'], 'source/config changed: ' + asset['path'])
    checkpoint = json.loads(Path(meta['checkpoint_config']['path']).read_text())
    if item['expected']['n_action_steps'] == 'checkpoint_default':
        require(expected['n_action_steps'] == checkpoint['n_action_steps'], 'checkpoint default horizon mismatch')
    if item['expected']['dtype'] == 'checkpoint_default' and 'dtype' in checkpoint:
        require(expected['dtype'] == checkpoint['dtype'], 'checkpoint default dtype mismatch')
    n = item['n_episodes']
    require(len(records) == n, 'incorrect number of episode records')
    identity = dict(work_item_id=item['id'], campaign=item['campaign'], policy=item['policy_label'],
                    policy_label=item['policy_label'], task=item['task'], dx=item['dx'], dy=item['dy'], seed=item['seed'])
    for e, record in enumerate(records):
        require(record['attempt_id'] == ident and all(record[k] == v for k, v in identity.items()), 'episode identity mismatch')
        require(type(record['episode']) is int and type(record['bank_state']) is int and
                record['episode'] == record['bank_state'] == e, 'states must occur once in order')
        require(record['passed_seed'] == item['seed'] + e and record['pin_exact'] is True, 'seed/pin mismatch')
        require(type(record['success']) is bool, 'success must be boolean')
        require(type(record['steps']) is int and 1 <= record['steps'] <= CAP, 'invalid action count')
        require(record['success'] or record['steps'] == CAP, 'failure before cap')
        require(type(record['finalise_count']) is int and record['finalise_count'] == 1, 'episode finalised more than once')
        require(type(record['counter_before_pin']) is int and record['counter_before_pin'] ==
                (0 if e == 0 else e + int(records[e - 1]['success'])), 'reset counter lifecycle mismatch')
        require(finite(record['elapsed_s']) and record['elapsed_s'] > 0, 'invalid episode time')
    info_path = directory / 'eval_info.json'
    require(sha256(info_path) == pointer['eval_info_sha256'] == meta['eval_info']['sha256'], 'stale eval_info.json')
    info = json.loads(info_path.read_text())
    tasks = info['per_task']
    require(len(tasks) == 1 and tasks[0]['task_id'] == item['task'] and
            tasks[0].get('task_group', 'libero_object') == 'libero_object', 'eval_info task mismatch')
    metrics = tasks[0]['metrics']
    successes = metrics['successes']
    require(len(successes) == n and all(type(s) is bool for s in successes), 'invalid eval_info successes')
    require(successes == [r['success'] for r in records], 'ordered successes disagree with eval_info')
    rewards = metrics['sum_rewards']
    require(len(rewards) == n and all(finite(r) and r == int(s) for r, s in zip(rewards, successes)),
            'original reward-based row and pinned success disagree')
    process = None
    if require_exit:
        process = json.loads((directory / ('pinned_process.attempt-' + ident + '.json')).read_text())
        require(process['attempt_id'] == ident and process['work_item_id'] == item['id'], 'process identity mismatch')
        require(type(process['raw_exit']) is int and type(process['returncode']) is int and
                process['raw_exit'] == process['returncode'] == 0, 'attempt process did not exit cleanly')
        require(all(finite(process[k]) for k in ('started_at', 'finished_at')) and
                process['started_at'] <= pointer['started_at'] <= pointer['finished_at'] <= process['finished_at'],
                'process times do not enclose published attempt')
    return dict(records=records, meta=meta, pointer=pointer, process=process, success=sum(successes) / n)


def smoke_effective_item(root, item):
    path = eval_dir(root, item) / 'smoke_item.final.json'
    if not item.get('smoke_require_cap') or not path.exists():
        return item
    effective = json.loads(path.read_text())['item']
    allowed = {'id', 'n_episodes', 'output_dir', 'argv'}
    require({k: v for k, v in effective.items() if k not in allowed} ==
            {k: v for k, v in item.items() if k not in allowed}, 'smoke extension changed configuration')
    require(effective['n_episodes'] in (2, 4, 8, 16, 32, 50) and effective['n_episodes'] >= item['n_episodes'],
            'invalid smoke extension population')
    return effective


def validate_smoke(root, items):
    report = {'passed': True, 'items': [], 'extend_required': []}
    require(items and len({i['id'] for i in items}) == len(items), 'smoke requires distinct evaluations')
    for item in items:
        row = dict(id=item['id'], policy=item['policy'], passed=False)
        try:
            effective = smoke_effective_item(root, item)
            result = validate_eval(root, effective)
            if item.get('smoke_require_cap'):
                require(result['meta']['n_action_steps'] == 50, 'pi0 cap smoke must use checkpoint default 50')
                if not any(not r['success'] and r['steps'] == CAP and r['finalise_count'] == 1 for r in result['records']):
                    report['extend_required'].append(item['id'])
                    raise ValueError('extend pi0 states: no failed 280-action episode')
            row.update(passed=True, loaded_argument_check=True, episodes=len(result['records']),
                       attempt_id=result['pointer']['attempt_id'], output_dir=effective['output_dir'])
        except (ValueError, OSError, KeyError, TypeError) as exc:
            row['error'] = str(exc)
            report['passed'] = False
        report['items'].append(row)
    return report


def aggregate(root, items):
    require(len({i['id'] for i in items}) == len(items), 'duplicate work-item ids')
    require(len({i['output_dir'] for i in items}) == len(items), 'duplicate eval output paths')
    totals = defaultdict(lambda: dict(expected=0, validated=0, episodes=0, successes=0))
    policies = defaultdict(lambda: dict(expected=0, validated=0, episodes=0, successes=0))
    errors = []
    for item in items:
        keys = [(item['group'], 'all'), (item['group'], item['part'])]
        pk = (item['group'], item['policy'])
        for key in keys:
            totals[key]['expected'] += 1
        policies[pk]['expected'] += 1
        try:
            result = validate_eval(root, item)
            for acc in [totals[k] for k in keys] + [policies[pk]]:
                acc['validated'] += 1
                acc['episodes'] += len(result['records'])
                acc['successes'] += sum(r['success'] for r in result['records'])
        except (ValueError, OSError, KeyError, TypeError) as exc:
            errors.append(dict(id=item['id'], error=str(exc), published=(eval_dir(root, item) / POINTER).exists()))
    for acc in list(totals.values()) + list(policies.values()):
        acc['complete'] = acc['validated'] == acc['expected']
        acc['validated_success_pct'] = 100 * acc['successes'] / acc['episodes'] if acc['episodes'] else None
        acc['success_pct'] = acc['validated_success_pct'] if acc['complete'] else None
    return dict(passed=not errors, groups=[dict(group=g, part=p, **v) for (g, p), v in totals.items()],
                policies=[dict(group=g, policy=p, **v) for (g, p), v in policies.items()], incomplete=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'), help='evaluation working directory')
    parser.add_argument('--worklist', type=Path, required=True, help='the work items to validate (JSONL)')
    parser.add_argument('--smoke', action='store_true', help='validate the items as smoke evaluations')
    args = parser.parse_args()
    items = read_jsonl(args.worklist)
    result = validate_smoke(args.root, items) if args.smoke else aggregate(args.root, items)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
