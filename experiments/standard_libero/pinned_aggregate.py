#!/usr/bin/env python3
"""Validate the pinned standard-LIBERO cells of a run directory and export per-arm rates and episodes.

Reads WORK_ROOT/results/eval/libero/<suite>/<endpoint>/<arm>/chunk_<t>_<t>/ for every cell of the
selected blocks, validates each attempt (final pointer, configuration record, the 50 pinned states
in order, success and step bookkeeping, agreement with eval_info.json) and joins the ten tasks of an
arm into one row. Only complete arms enter the rows and the exports; incomplete arms are listed on
stderr and make the exit status 1. No LeRobot imports.

  python3 pinned_aggregate.py --root WORK_ROOT --format episodes > episodes.jsonl
  python3 pinned_aggregate.py --episodes episodes.jsonl --format e0 > endpoint_rates.json
  python3 pinned_aggregate.py --episodes episodes.jsonl --format suffix > suffix_rates.json

Formats
  rows      the validated rows: {"rows": [...], "incomplete": [...]}
  episodes  one JSON object per line: policy, suite, arm, horizon (null for the checkpoint default),
            default_horizon, suffix_words, task, state, success, steps, counter_before_pin
  e0        one record per execution-horizon endpoint of blocks 1, 2 and 4: suite, policy
            (policy_h<horizon> for a set horizon), tasks, n, successes, success_pct
  suffix    one record per policy and k on libero_object: the k=0 arm ("clean") and the suffixed
            arm side by side with delta_pp
--episodes rebuilds the rows from an episodes export instead of a run directory, so the e0 and
suffix formats can be produced from a recorded episodes file.
--blocks limits the cells that are read and the completeness check to the blocks that were run.
--exceptions names a JSON list of recorded missing outcomes (an aborted episode is a missing
outcome, not a failure; see cell_exception). Without it every cell must hold all 50 states.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import re
import sys

from eval_pinned import read_filler, suffix
from pinned_common import (LIMITS, POLICIES, require, full_cells, smoke_cells, population,
                           cell_dir, arm_name, endpoint)
from pinned_config_check import validate_metadata


def read_attempt(directory):
    directory = Path(directory)
    pointer = json.loads((directory / 'pinned_episodes.final.json').read_text())
    ident, filename = pointer['attempt_id'], pointer['attempt_file']
    require(isinstance(ident, str) and re.fullmatch(r'\d+-\d+', ident) is not None and
            filename == 'pinned_episodes.attempt-' + ident + '.jsonl' and Path(filename).name == filename,
            'invalid attempt pointer')
    require(all(isinstance(pointer[k], (float, int)) and math.isfinite(pointer[k]) for k in
                ('started_at', 'finished_at')) and pointer['finished_at'] >= pointer['started_at'],
            'invalid attempt times')
    records = [json.loads(line) for line in (directory / filename).read_text().splitlines()]
    meta = json.loads((directory / ('pinned_config.attempt-' + ident + '.json')).read_text())
    require(meta['attempt_id'] == ident, 'configuration attempt id disagreement')
    return pointer, meta, records


def cell_exception(exceptions, cell):
    """The recorded missing-outcome decision for this cell, or None.

    `exceptions` is a JSON file holding a list of entries {policy, suite, horizon, suffix_words,
    task, missing_states, reason, decision}. An aborted episode is recorded as a missing outcome,
    not a failure: the remaining states are run in their own process with a wrapper that starts
    from an offset state, and the rate is over the evaluated episodes with bounds over the missing.
    """
    if exceptions is None or not Path(exceptions).exists():
        return None
    p, s, h, k, task = cell
    matches = [e for e in json.loads(Path(exceptions).read_text())
               if (e['policy'], e['suite'], e['horizon'], e['suffix_words'], e['task']) == (p, s, h, k, task)]
    require(len(matches) <= 1, 'duplicate exception entries')
    if not matches:
        return None
    entry = matches[0]
    require(entry['missing_states'] and all(type(v) is int and 0 <= v < 50 for v in entry['missing_states'])
            and entry.get('reason') and entry.get('decision'), 'invalid exception entry')
    return entry


def load_cell(root, cell, smoke=False, exceptions=None, vanilla=None):
    p, s, h, k, task = cell
    exception = None if smoke else cell_exception(exceptions, cell)
    states = [e for e in range(50) if not exception or e not in exception['missing_states']]
    directory = cell_dir(root, cell, smoke)
    pointer, meta, records = read_attempt(directory)
    random_arm = isinstance(k, str) and k.startswith('rw2d')
    expected = {'policy': p, 'suite': s, 'arm': arm_name(k, smoke), 'horizon': h,
                'suffix_words': 2 if random_arm else k, 'task': task}
    require(all(meta[key] == value for key, value in expected.items()), 'configuration cell identity mismatch')
    validate_metadata(meta, root, vanilla)
    n = len(records)
    require(n in ((4, 8) if smoke and cell == smoke_cells()[0] else
                  (len(states),) if exception else (population(cell, smoke),)),
            'expected exactly the prescribed episode population')
    if exception is None:
        states = list(range(n))
    text = suffix(meta['original_instruction'], 0 if random_arm else k or 0, read_filler())
    seen = set()
    for e, r in enumerate(records):
        if random_arm:
            from random_words import instruction
            text, words = instruction(meta['original_instruction'], int(k[-1]), s, task, states[e])
            require(r.get('words') == words and r.get('draw') == int(k[-1]) and r.get('k') == 2,
                    'random word provenance mismatch')
        require(r['attempt_id'] == pointer['attempt_id'], 'attempt id disagreement')
        require(all(r[key] == value for key, value in expected.items() if key != 'horizon'),
                'record cell identity mismatch')
        require(type(r['horizon']) is int and r['horizon'] == meta['n_action_steps'], 'record horizon mismatch')
        pair = (r['task'], r['state'])
        require(pair not in seen, 'duplicate (task, state)')
        seen.add(pair)
        require(type(r['state']) is int and type(r['episode']) is int and
                r['state'] == states[e] and r['episode'] == states[e] and r['pin_exact'] is True,
                'invalid state order or pin')
        require(type(r['success']) is bool, 'success must be boolean')
        require(type(r['steps']) is int and 1 <= r['steps'] <= LIMITS[s], 'invalid action count')
        require(r['success'] or r['steps'] == LIMITS[s], 'failed episode ended before cutoff')
        require(type(r['counter_before_pin']) is int and r['counter_before_pin'] ==
                (0 if e == 0 else records[e - 1]['state'] + 1 + int(records[e - 1]['success'])),
                'counter reset lifecycle mismatch')
        require(r['instruction'] == text, 'instruction disagreement')
        require(r['task_seen_by_preprocessor'] == text, 'preprocessor instruction mismatch')
        require(isinstance(r['elapsed_s'], (int, float)) and not isinstance(r['elapsed_s'], bool) and
                math.isfinite(r['elapsed_s']) and r['elapsed_s'] > 0, 'invalid elapsed time')
    info = json.loads((directory / 'eval_info.json').read_text())
    per = info['per_task']
    require(len(per) == 1 and per[0]['task_id'] == task and per[0].get('task_group', s) == s,
            'eval_info task mismatch')
    successes = per[0]['metrics']['successes']
    require(len(successes) == n and all(type(v) is bool for v in successes), 'invalid eval_info success sequence')
    require(successes == [r['success'] for r in records], 'episode-by-episode success disagreement')
    if exception:
        pointer = dict(pointer, missing=[dict(task=task, state=v, reason=exception['reason'],
                                              decision=exception['decision'])
                                         for v in exception['missing_states']])
    return records, meta, pointer


EPISODE_KEYS = ('task', 'state', 'success', 'steps', 'counter_before_pin')


def bounds(row, missing):
    """The rate with every missing outcome counted as failure / as success, over the full budget."""
    total = row['n'] + len(missing)
    return dict(missing_as_failure=round(100 * row['successes'] / total, 2),
                missing_as_success=round(100 * (row['successes'] + len(missing)) / total, 2))


def aggregate(root, blocks=(1, 2, 3, 4), exceptions=None, vanilla=None):
    root = Path(root)
    groups = {}
    for cell in full_cells(blocks):
        groups.setdefault(cell[:4], []).append(cell)
    out = {'rows': [], 'incomplete': []}
    for (p, s, h, k), cells in groups.items():
        identity = dict(policy=p, suite=s, arm=arm_name(k), horizon=h, suffix_words=2 if isinstance(k, str) else k)
        records, errors, metas, ids, missing = [], [], [], [], []
        folder = cell_dir(root, cells[0]).parent
        expected_dirs = {cell_dir(root, c).name for c in cells}
        extras = sorted(path.name for path in folder.glob('chunk_*') if path.name not in expected_dirs)
        if extras:
            errors.append('unexpected/duplicate task chunks: ' + ', '.join(extras))
        for cell in cells:
            try:
                rec, meta, pointer = load_cell(root, cell, exceptions=exceptions, vanilla=vanilla)
                records.extend(rec)
                metas.append(meta)
                ids.append(pointer['attempt_id'])
                missing.extend(pointer.get('missing', []))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append('task %d: %s' % (cell[-1], exc))
        if not errors:
            # Each task has distinct benchmark assets, but route/checkpoint/config must agree.
            keys = ('checkpoint_path', 'checkpoint_config', 'n_action_steps', 'default_horizon',
                    'chunk_size', 'control_mode', 'rename_map', 'libero_py', 'lerobot_eval_py')
            if any(any(m[key] != metas[0][key] for key in keys) for m in metas):
                errors.append('configuration differs across tasks')
        if errors:
            out['incomplete'].append(dict(identity, errors=errors, tasks=len(metas), n=len(records),
                                           successes=sum(r['success'] for r in records), success_pct=None))
            continue
        row = dict(identity, default_horizon=metas[0]['default_horizon'], n=len(records), tasks=len(cells),
                   successes=sum(r['success'] for r in records), attempt_ids=ids,
                   episodes=[{key: r[key] for key in EPISODE_KEYS} for r in records])
        row['success_pct'] = round(100 * row['successes'] / row['n'], 1)
        if missing:
            row['missing'] = missing
            row['bounds_pct'] = bounds(row, missing)
        out['rows'].append(row)
    return out


def rows_from_episodes(path):
    """Rebuild the rows from an episodes export (--format episodes), plain or gzip-compressed."""
    groups = {}
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r['policy'], r['suite'], r['arm'], r['horizon'], r['suffix_words'])
            group = groups.setdefault(key, dict(default_horizon=r['default_horizon'], episodes=[]))
            require(group['default_horizon'] == r['default_horizon'], 'default_horizon differs within %s' % (key,))
            require(type(r['success']) is bool, 'success must be boolean')
            group['episodes'].append({k: r[k] for k in EPISODE_KEYS})
    out = {'rows': [], 'incomplete': []}
    for (p, s, arm, h, k), group in groups.items():
        episodes = group['episodes']
        units = {(e['task'], e['state']) for e in episodes}
        require(len(units) == len(episodes), 'duplicate (task, state) in %s' % ((p, s, arm, h, k),))
        row = dict(policy=p, suite=s, arm=arm, horizon=h, suffix_words=k, default_horizon=group['default_horizon'],
                   n=len(episodes), tasks=len({e['task'] for e in episodes}),
                   successes=sum(e['success'] for e in episodes), attempt_ids=[], episodes=episodes)
        row['success_pct'] = round(100 * row['successes'] / row['n'], 1)
        missing = sorted({(t, v) for t in range(10) for v in range(50)} - units)
        if missing:
            row['missing'] = [dict(task=t, state=v, reason='absent from the episodes file', decision=None)
                              for t, v in missing]
            row['bounds_pct'] = bounds(row, missing)
        out['rows'].append(row)
    return out


def stats(row):
    return {k: row[k] for k in ('tasks', 'n', 'successes', 'success_pct')} if row else dict(
        tasks=0, n=0, successes=0, success_pct=None)


def export(result, fmt):
    if fmt == 'rows':
        return result
    if fmt == 'episodes':
        return [dict({k: row[k] for k in ('policy', 'suite', 'arm', 'horizon', 'default_horizon', 'suffix_words')},
                     **episode) for row in result['rows'] for episode in row['episodes']]
    lookup = {(r['policy'], r['suite'], r['horizon'], r['suffix_words']): r for r in result['rows'] if not r['arm'].startswith('rw2d')}
    partial = {(r['policy'], r['suite'], r['horizon'], r['suffix_words']): r
               for r in result['incomplete'] if 'policy' in r and not r['arm'].startswith('rw2d')}
    if fmt == 'e0':
        output = []
        for p, s, h, k in dict.fromkeys(c[:4] for c in full_cells((1, 2, 4))):
            row = lookup.get((p, s, h, k))
            summary = stats(row or partial.get((p, s, h, k)))
            value = dict(suite=s, policy=endpoint(p, h), chunks=summary['tasks'], **summary)
            if row is not None and row.get('missing'):
                value['missing'] = row['missing']
                value['bounds_pct'] = row['bounds_pct']
            if row is None:
                value['incomplete'] = 'requires ten fully validated tasks and 500 episodes'
            output.append(value)
        return output
    output = []
    for p in POLICIES:
        clean = lookup.get((p, 'libero_object', None, 0))
        for k in (0, 2, 8, 32):
            row = lookup.get((p, 'libero_object', None, k))
            value = dict(policy=p, suite='libero_object', suffix_words=k,
                         clean=stats(clean or partial.get((p, 'libero_object', None, 0))),
                         suffixed=stats(row or partial.get((p, 'libero_object', None, k))))
            if row and clean:
                value['delta_pp'] = round(row['success_pct'] - clean['success_pct'], 1)
            else:
                value['incomplete'] = 'clean %d/%d, suffixed %d/%d' % (
                    value['clean']['tasks'], value['clean']['n'], value['suffixed']['tasks'], value['suffixed']['n'])
            output.append(value)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, help='the run directory (WORK_ROOT) holding results/eval/libero')
    parser.add_argument('--episodes', type=Path, help='an episodes export to rebuild the rows from instead of --root')
    parser.add_argument('--blocks', default='1 2 3 4', help='space-separated blocks to read (default "1 2 3 4")')
    parser.add_argument('--exceptions', type=Path, help='JSON list of recorded missing outcomes (see cell_exception)')
    parser.add_argument('--vanilla-root', type=Path, help='the LIBERO checkout (default: LIBERO_VANILLA_ROOT)')
    parser.add_argument('--format', choices=('rows', 'e0', 'suffix', 'episodes'), default='rows')
    args = parser.parse_args()
    require((args.root is None) != (args.episodes is None), 'pass exactly one of --root and --episodes')
    if args.episodes is not None:
        result = rows_from_episodes(args.episodes)
    else:
        blocks = tuple(int(b) for b in args.blocks.split())
        result = aggregate(args.root, blocks, args.exceptions, args.vanilla_root)
    for entry in result['incomplete']:
        print('INCOMPLETE ' + json.dumps(entry), file=sys.stderr)
    output = export(result, args.format)
    if args.format == 'episodes':
        for row in output:
            print(json.dumps(row, allow_nan=False))
    else:
        print(json.dumps(output, indent=2, allow_nan=False))
    print('complete=%d incomplete=%d' % (len(result['rows']), len(result['incomplete'])), file=sys.stderr)
    return 1 if result['incomplete'] else 0


if __name__ == '__main__':
    sys.exit(main())
