import json
from pathlib import Path
import subprocess
import sys

import pytest

import pinned_aggregate as ag
from pinned_common import cell_dir, full_cells
from conftest import make_cell, SCRATCH


def mutate(attempt, fn):
    records = [json.loads(s) for s in attempt.path.read_text().splitlines()]
    fn(records)
    attempt.path.write_text('\n'.join(json.dumps(r) for r in records) + '\n')


def test_complete_and_incomplete_arms(tmp_path):
    for k in (None, 0, 8):
        for t in range(10):
            make_cell(tmp_path, ('pi05', 'libero_object', None, k, t))
    result = ag.aggregate(tmp_path)
    assert len(result['rows']) == 3
    assert len(result['incomplete']) == 133
    assert all(r['n'] == 500 and r['tasks'] == 10 and r['successes'] == 250 for r in result['rows'])
    assert all(r['default_horizon'] == 50 for r in result['rows'])
    suffix = [r for r in ag.export(result, 'suffix') if r['policy'] == 'pi05']
    assert suffix[0]['suffix_words'] == 0 and suffix[0]['delta_pp'] == 0
    assert suffix[0]['clean'] == suffix[0]['suffixed']
    assert suffix[2]['delta_pp'] == 0
    assert 'incomplete' in suffix[1]
    e0 = next(r for r in ag.export(result, 'e0') if r['policy'] == 'pi05' and r['suite'] == 'libero_object')
    assert e0 == dict(policy='pi05', suite='libero_object', chunks=10, tasks=10, n=500, successes=250, success_pct=50.)
    episodes = ag.export(result, 'episodes')
    assert len(episodes) == 1500
    assert set(episodes[0]) == {'policy', 'suite', 'arm', 'horizon', 'default_horizon', 'suffix_words',
                                 'task', 'state', 'success', 'steps', 'counter_before_pin'}
    (cell_dir(tmp_path, ('pi05', 'libero_object', None, None, 9)) / 'pinned_episodes.final.json').unlink()
    partial = ag.aggregate(tmp_path)
    assert len(partial['rows']) == 2
    exported = next(r for r in ag.export(partial, 'e0')
                    if r['policy'] == 'pi05' and r['suite'] == 'libero_object')
    assert exported['n'] == 450 and exported['tasks'] == exported['chunks'] == 9
    assert exported['success_pct'] is None and 'incomplete' in exported


def test_blocks_limit_the_cells_read(tmp_path):
    for t in range(10):
        make_cell(tmp_path, ('molmoact2', 'libero_10', None, None, t))
    result = ag.aggregate(tmp_path, blocks=(4,))
    assert len(result['rows']) == 1 and len(result['incomplete']) == 7
    assert len(ag.aggregate(tmp_path)['incomplete']) == 135
    e0 = {(r['suite'], r['policy']): r for r in ag.export(result, 'e0')}
    assert e0[('libero_10', 'molmoact2')]['success_pct'] == 50.0
    assert 'incomplete' in e0[('libero_object', 'molmoact2')] and 'incomplete' in e0[('libero_10', 'pi0')]


@pytest.mark.parametrize('failure,pattern', [
    ('pointer', 'final.json'), ('duplicate', 'duplicate'), ('order', 'state order'), ('pin', 'state order'),
    ('attempt', 'attempt id'), ('instruction', 'instruction'), ('preprocessor', 'preprocessor'),
    ('early', 'before cutoff'), ('overrun', 'action count'), ('counter', 'counter'), ('short', 'exactly'),
    ('horizon', 'horizon'), ('success_order', 'success disagreement'), ('task', 'task mismatch'),
    ('traversal', 'pointer'), ('meta', 'configuration cell'), ('hash', 'hash'), ('nan', 'elapsed'),
    ('default', 'default mismatch')])
def test_refusals(tmp_path, failure, pattern):
    cell = ('pi05', 'libero_object', None, None, 0)
    directory, a, meta = make_cell(tmp_path, cell, smoke=True)
    if failure == 'pointer':
        a.pointer.unlink()
    elif failure in ('success_order', 'task'):
        p = directory / 'eval_info.json'
        data = json.loads(p.read_text())
        if failure == 'task':
            data['per_task'][0]['task_id'] = 2
        else:
            data['per_task'][0]['metrics']['successes'].reverse()
        p.write_text(json.dumps(data))
    elif failure == 'traversal':
        data = json.loads(a.pointer.read_text())
        data['attempt_file'] = '../' + data['attempt_file']
        a.pointer.write_text(json.dumps(data))
    elif failure in ('meta', 'hash', 'default'):
        if failure == 'meta':
            meta['task'] = 3
        elif failure == 'default':
            meta['default_horizon'] = 10
        else:
            meta['bddl']['sha256'] = 'bad'
        (directory / ('pinned_config.attempt-' + a.id + '.json')).write_text(json.dumps(meta))
    else:
        funcs = {'duplicate': lambda r: r[1].update(state=0), 'order': lambda r: r.reverse(),
                 'pin': lambda r: r[0].update(pin_exact=False), 'attempt': lambda r: r[0].update(attempt_id='x'),
                 'instruction': lambda r: r[0].update(instruction='wrong'),
                 'preprocessor': lambda r: r[0].update(task_seen_by_preprocessor='wrong'),
                 'early': lambda r: r[1].update(steps=279), 'overrun': lambda r: r[1].update(steps=281),
                 'counter': lambda r: r[1].update(counter_before_pin=1), 'short': lambda r: r.pop(),
                 'horizon': lambda r: r[0].update(horizon=25), 'nan': lambda r: r[0].update(elapsed_s=float('nan'))}
        mutate(a, funcs[failure])
    with pytest.raises((ValueError, OSError), match=pattern):
        ag.load_cell(tmp_path, cell, True)


def test_unexpected_chunks_and_config_drift(tmp_path):
    for t in range(10):
        make_cell(tmp_path, ('pi05', 'libero_object', None, None, t))
    folder = cell_dir(tmp_path, ('pi05', 'libero_object', None, None, 0)).parent
    (folder / 'chunk_0_9').mkdir()
    result = ag.aggregate(tmp_path)
    assert not result['rows'] and any('unexpected/duplicate' in str(r) for r in result['incomplete'])


def test_asset_mutation_refused(tmp_path):
    cell = ('pi05', 'libero_object', None, 0, 0)
    d, a, meta = make_cell(tmp_path, cell)
    Path(meta['init_states']['path']).write_text('changed')
    with pytest.raises(ValueError, match='asset changed'):
        ag.load_cell(tmp_path, cell)


def test_vanilla_root_required_for_validation(tmp_path, monkeypatch):
    cell = ('pi05', 'libero_object', None, None, 0)
    make_cell(tmp_path, cell)
    monkeypatch.delenv('LIBERO_VANILLA_ROOT')
    with pytest.raises(ValueError, match='LIBERO_VANILLA_ROOT'):
        ag.load_cell(tmp_path, cell)
    assert len(ag.load_cell(tmp_path, cell, vanilla=str(tmp_path / 'LIBERO-vanilla'))[0]) == 50
    with pytest.raises(ValueError, match='non-vanilla'):
        ag.load_cell(tmp_path, cell, vanilla=str(tmp_path / 'elsewhere'))


def test_rows_from_episodes_reproduce_the_cell_exports(tmp_path):
    for k in (None, 0, 8):
        for t in range(10):
            make_cell(tmp_path, ('pi05', 'libero_object', None, k, t))
    for t in range(10):
        make_cell(tmp_path, ('pi05', 'libero_object', 10, None, t))
    from_cells = ag.aggregate(tmp_path)
    path = tmp_path / 'episodes.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in ag.export(from_cells, 'episodes')) + '\n')
    from_file = ag.rows_from_episodes(path)
    assert from_file['incomplete'] == []
    assert ag.export(from_file, 'e0') == ag.export(from_cells, 'e0')
    assert ag.export(from_file, 'suffix') == ag.export(from_cells, 'suffix')
    assert ag.export(from_file, 'episodes') == ag.export(from_cells, 'episodes')
    # An arm short of the 500-episode budget carries its missing units and rate bounds.
    lines = path.read_text().splitlines()
    dropped = json.loads(lines[0])
    path.write_text('\n'.join(lines[1:]) + '\n')
    row = next(r for r in ag.rows_from_episodes(path)['rows'] if r['horizon'] == dropped['horizon']
               and r['suffix_words'] == dropped['suffix_words'])
    assert row['n'] == 499 and row['missing'] == [dict(task=dropped['task'], state=dropped['state'],
                                                       reason='absent from the episodes file', decision=None)]
    assert row['bounds_pct'] == dict(missing_as_failure=round(100 * row['successes'] / 500, 2),
                                     missing_as_success=round(100 * (row['successes'] + 1) / 500, 2))
    path.write_text('\n'.join(lines + [lines[0]]) + '\n')
    with pytest.raises(ValueError, match='duplicate'):
        ag.rows_from_episodes(path)


def test_cli_output_only_json(tmp_path):
    result = subprocess.run([sys.executable, str(SCRATCH / 'pinned_aggregate.py'), '--root', str(tmp_path)],
                            capture_output=True, text=True)
    assert result.returncode == 1
    data = json.loads(result.stdout)
    assert set(data) == {'rows', 'incomplete'} and len(data['incomplete']) == 136
    result = subprocess.run([sys.executable, str(SCRATCH / 'pinned_aggregate.py'), '--root', str(tmp_path),
                             '--format', 'e0'], capture_output=True, text=True)
    names = {r['policy'] for r in json.loads(result.stdout)}
    assert {'pi05', 'pi05_h5', 'pi05_h10', 'pi05_h25'} <= names
    episodes = tmp_path / 'episodes.jsonl'
    episodes.write_text(json.dumps(dict(policy='pi0', suite='libero_goal', arm='pinned', horizon=None, default_horizon=50,
                                        suffix_words=None, task=0, state=0, success=True, steps=1, counter_before_pin=0)) + '\n')
    result = subprocess.run([sys.executable, str(SCRATCH / 'pinned_aggregate.py'), '--episodes', str(episodes),
                             '--format', 'rows'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout)['rows']
    assert len(rows) == 1 and rows[0]['n'] == 1 and len(rows[0]['missing']) == 499
    result = subprocess.run([sys.executable, str(SCRATCH / 'pinned_aggregate.py'), '--root', str(tmp_path),
                             '--episodes', str(episodes)], capture_output=True, text=True)
    assert result.returncode != 0


def test_recorded_missing_state_exception(tmp_path):
    # A missing outcome: SmolVLA+ libero_10 h=10 task 8, state 0 was not evaluated.
    cell = ('smolvla_plus', 'libero_10', 10, None, 8)
    directory, a, meta = make_cell(tmp_path, cell)
    # Rewrite the attempt as the offset process would: states 1..49, counter 0 first, then state+1+success.
    records = [json.loads(s) for s in a.path.read_text().splitlines()][1:]
    prev = None
    for r in records:
        r['counter_before_pin'] = 0 if prev is None else prev['state'] + 1 + int(prev['success'])
        prev = r
    a.path.write_text('\n'.join(json.dumps(r) for r in records) + '\n')
    (directory / 'eval_info.json').write_text(json.dumps({'per_task': [dict(task_id=8, task_group='libero_10',
        metrics={'successes': [r['success'] for r in records]})]}))
    with pytest.raises(ValueError, match='population'):
        ag.load_cell(tmp_path, cell)
    exceptions = tmp_path / 'missing_outcomes.json'
    exceptions.write_text(json.dumps([dict(
        policy='smolvla_plus', suite='libero_10', horizon=10, suffix_words=None, task=8, missing_states=[0],
        reason='simulator abort', decision='missing outcome, recorded 2026-09-24')]))
    loaded, _, pointer = ag.load_cell(tmp_path, cell, exceptions=exceptions)
    assert [r['state'] for r in loaded] == list(range(1, 50))
    assert pointer['missing'] == [dict(task=8, state=0, reason='simulator abort',
                                       decision='missing outcome, recorded 2026-09-24')]
    # Another cell is unaffected by the exception file.
    other = ('smolvla_plus', 'libero_10', 10, None, 7)
    make_cell(tmp_path, other)
    assert len(ag.load_cell(tmp_path, other, exceptions=exceptions)[0]) == 50
    for t in (0, 1, 2, 3, 4, 5, 6, 9):
        make_cell(tmp_path, ('smolvla_plus', 'libero_10', 10, None, t))
    row = next(r for r in ag.aggregate(tmp_path, blocks=(1,), exceptions=exceptions)['rows'])
    assert row['n'] == 499 and len(row['missing']) == 1 and set(row['bounds_pct']) == {'missing_as_failure', 'missing_as_success'}
    e0 = next(r for r in ag.export({'rows': [row], 'incomplete': []}, 'e0') if r['policy'] == 'smolvla_plus_h10' and r['suite'] == 'libero_10')
    assert e0['n'] == 499 and e0['missing'] == row['missing']
