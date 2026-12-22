#!/usr/bin/env python3
"""Validate the complete arms of the LIBERO-Goal instruction experiment; stdout is exactly one JSON object.

Reads WORK_ROOT/results/eval/libero/libero_goal/<policy>/goalinstr_<condition>/chunk_<t>_<t>/ for
the eight policies, five conditions and ten tasks, validates each cell (final pointer, 50 pinned
states in order, success and step bookkeeping, goal-predicate records, agreement with
eval_info.json) and joins the ten tasks of a (policy, condition) arm into one row with its
episodes. Only complete arms enter rows; incomplete arms are listed and make the exit status 1.

  python3 aggregate_goal_instruction.py --root WORK_ROOT > goal_aggregate.json

The output {"rows": [...], "incomplete": [...], "not_measurable": []} is the input of
build_goal_instruction.py --import.
"""
import argparse
import json
from pathlib import Path
import sys

from eval_goal_instruction import CONDITIONS, LANGUAGES, POLICIES, require


def expected_instruction(condition, task):
    from eval_goal_instruction import EXPECTED_SUFFIX8
    if condition == 'orig':
        return LANGUAGES[task]
    if condition == 'wrong':
        return LANGUAGES[(task + 1) % 10]
    if condition == 'empty':
        return ''
    return LANGUAGES[task] + ' ' + ' '.join(EXPECTED_SUFFIX8[task].split()[:int(condition[3:])])


def bits(value, name):
    require(isinstance(value, list) and len(value) == 10 and all(type(v) is bool for v in value),
            'invalid ' + name)
    return ''.join('1' if v else '0' for v in value)


def load_cell(directory, policy, condition, task, episodes):
    directory = Path(directory)
    pointer = json.loads((directory / 'goal_episodes.final.json').read_text())
    attempt_id = pointer['attempt_id']
    filename = pointer['attempt_file']
    require(isinstance(attempt_id, str) and filename == 'goal_episodes.attempt-' + attempt_id + '.jsonl'
            and Path(filename).name == filename, 'invalid attempt pointer')
    records = [json.loads(line) for line in (directory / filename).read_text().splitlines()]
    require(len(records) == episodes, 'expected exactly %d episode records' % episodes)
    seen = set()
    for e, r in enumerate(records):
        require(r['attempt_id'] == attempt_id, 'attempt id disagreement')
        require(r['policy'] == policy and r['condition'] == condition and r['task'] == task,
                'record policy/condition/task disagreement')
        pair = (r['task'], r['state'])
        require(pair not in seen, 'duplicate (task, state)')
        seen.add(pair)
        require(type(r['state']) is int and r['state'] == e and r['episode'] == e and
                r['pinned_state'] == e and r['pin_exact'] is True, 'invalid state order or pin')
        require(type(r['success']) is bool, 'success must be boolean')
        require(type(r['steps']) is int and 1 <= r['steps'] <= 300, 'invalid action count')
        require(r['success'] or r['steps'] == 300, 'failed episode ended before cutoff')
        require(type(r['counter_before_pin']) is int and r['counter_before_pin'] >= 0,
                'invalid counter before pin')
        expected_counter = 0 if e == 0 else e + int(records[e - 1]['success'])
        require(r['counter_before_pin'] == expected_counter, 'counter does not reflect route reset lifecycle')
        require(r['instruction'] == expected_instruction(condition, task), 'instruction disagreement')
        require(isinstance(r['task_seen_by_preprocessor'], str), 'missing preprocessor string')
        # This is before env_preprocessor, so any mismatch here violates the rollout contract.
        require(r['task_seen_by_preprocessor'] == r['instruction'], 'preprocessor instruction fallback/mismatch')
        bits(r['start'], 'start')
        bits(r['hit'], 'hit')
        require(isinstance(r['first_hit'], list) and len(r['first_hit']) == 10, 'invalid first_hit')
        for hit, first in zip(r['hit'], r['first_hit']):
            require((not hit and first is None) or
                    (hit and type(first) is int and 1 <= first <= r['steps']), 'inconsistent first_hit')
    require(seen == {(task, e) for e in range(episodes)}, 'missing states')
    info = json.loads((directory / 'eval_info.json').read_text())
    per = info['per_task']
    require(len(per) == 1 and per[0]['task_id'] == task and
            per[0].get('task_group', 'libero_goal') == 'libero_goal', 'eval_info task mismatch')
    successes = per[0]['metrics']['successes']
    require(len(successes) == episodes and all(type(v) is bool for v in successes),
            'invalid eval_info success sequence')
    require(successes == [r['success'] for r in records], 'episode-by-episode success disagreement')
    return records


def empty_error(text):
    text = text.lower()
    return ('empty' in text or 'nonempty' in text) and any(
        word in text for word in ('text', 'task', 'prompt', 'instruction', 'string'))


def aggregate(root):
    root = Path(root)
    base = root / 'results/eval/libero/libero_goal'
    cells = [(p, c, t) for p in POLICIES for c in CONDITIONS for t in range(10)]
    groups = {}
    for p, c, t in cells:
        groups.setdefault((p, c), []).append(t)
    out = {'rows': [], 'incomplete': [], 'not_measurable': []}
    for (policy, condition), tasks in groups.items():
        arm = 'goalinstr_' + condition
        folder = base / policy / arm
        records, errors = [], []
        expected_dirs = {'chunk_%d_%d' % (t, t) for t in tasks}
        extras = sorted(p.name for p in folder.glob('chunk_*') if p.name not in expected_dirs)
        if extras:
            errors.append('unexpected/duplicate task chunks: ' + ', '.join(extras))
        for task in tasks:
            directory = folder / ('chunk_%d_%d' % (task, task))
            try:
                records.extend(load_cell(directory, policy, condition, task, 50))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append('task %d: %s' % (task, exc))
        identity = dict(policy=policy, condition=condition, arm=arm)
        if errors:
            out['incomplete'].append(dict(identity, errors=errors))
            continue
        n = len(records)
        successes = sum(r['success'] for r in records)
        out['rows'].append(dict(identity, suite='libero_goal', condition_id='C%d' % CONDITIONS.index(condition),
            n=n, tasks=len(tasks), successes=successes, success_pct=round(100 * successes / n, 1),
            clean_pct=None, delta_pp=None,
            instructions={str(t): expected_instruction(condition, t) for t in tasks},
            episodes=[dict(task=r['task'], state=r['state'], success=r['success'], steps=r['steps'],
                counter_before_pin=r['counter_before_pin'], start=bits(r['start'], 'start'),
                hit=bits(r['hit'], 'hit'), first_hit=r['first_hit'],
                task_seen_by_preprocessor=r['task_seen_by_preprocessor']) for r in records]))
    clean = {r['policy']: r['success_pct'] for r in out['rows'] if r['condition'] == 'orig'}
    for row in out['rows']:
        row['clean_pct'] = clean.get(row['policy'])
        if row['condition'] != 'orig' and row['clean_pct'] is not None:
            row['delta_pp'] = round(row['success_pct'] - row['clean_pct'], 1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=Path('.'), help='the run directory (WORK_ROOT)')
    args = parser.parse_args()
    result = aggregate(args.root)
    print('complete=%d incomplete=%d not_measurable=%d' % tuple(len(result[k]) for k in
          ('rows', 'incomplete', 'not_measurable')), file=sys.stderr)
    for entry in result['incomplete']:
        print('INCOMPLETE ' + json.dumps(entry), file=sys.stderr)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 1 if result['incomplete'] else 0


if __name__ == '__main__':
    sys.exit(main())
