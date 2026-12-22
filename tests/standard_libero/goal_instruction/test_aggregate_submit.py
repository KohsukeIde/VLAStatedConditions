"""The Goal aggregator on synthetic cells, and the cell population and argument mapping of goal_launch."""
import json
import shlex
import sys

import pytest

import aggregate_goal_instruction as ag
import eval_goal_instruction as gi
import goal_launch as sub
from conftest import SCRATCH


def make_cell(root, policy='pi05', condition='orig', task=0, smoke=False):
    directory = sub.cell_dir(root, (policy, condition, task), smoke)
    n = 2 if smoke else 50
    attempt = gi.Attempt(directory)
    records = []
    for state in range(n):
        success = state % 2 == 0
        record = dict(policy=policy, condition=condition, task=task, episode=state, state=state,
            pinned_state=state, pin_exact=True, counter_before_pin=0 if state == 0 else state + (state % 2),
            instruction=ag.expected_instruction(condition, task), success=success,
            steps=1 if success else 300, start=[False] * 10, hit=[success] + [False] * 9,
            first_hit=[1 if success else None] + [None] * 9,
            task_seen_by_preprocessor=ag.expected_instruction(condition, task), elapsed_s=1.0 if success else 150.0)
        attempt.write(record)
        records.append(record)
    attempt.publish()
    (directory / 'eval_info.json').write_text(json.dumps({'per_task': [dict(task_id=task,
        task_group='libero_goal', metrics={'successes': [r['success'] for r in records]})]}))
    return directory, attempt


def mutate_attempt(attempt, fn):
    records = [json.loads(line) for line in attempt.path.read_text().splitlines()]
    fn(records)
    attempt.path.write_text('\n'.join(json.dumps(r) for r in records) + '\n')


def test_aggregate_complete_rows_and_missing_task(tmp_path):
    for condition in ('orig', 'wrong'):
        for task in range(10):
            make_cell(tmp_path, condition=condition, task=task)
    result = ag.aggregate(tmp_path)
    assert len(result['rows']) == 2 and result['not_measurable'] == []
    for row in result['rows']:
        assert row['n'] == 500 and row['successes'] == 250 and row['tasks'] == 10
        assert type(row['successes']) is int
        assert row['clean_pct'] == 50.0
        assert row['delta_pp'] == (None if row['condition'] == 'orig' else 0.0)
        assert row['episodes'][0]['hit'] == '1000000000'
    (sub.cell_dir(tmp_path, ('pi05', 'orig', 9)) / 'goal_episodes.final.json').unlink()
    result = ag.aggregate(tmp_path)
    assert len(result['rows']) == 1
    assert result['rows'][0]['clean_pct'] is None and result['rows'][0]['delta_pp'] is None
    assert any(r.get('condition') == 'orig' for r in result['incomplete'])


@pytest.mark.parametrize('failure,match', [
    ('pointer', 'goal_episodes.final.json'), ('duplicate', 'duplicate'), ('order', 'state order'),
    ('success', 'success disagreement'), ('pin', 'state order'), ('attempt', 'attempt id'),
    ('instruction', 'instruction disagreement'), ('hit', 'first_hit'), ('traversal', 'pointer'),
    ('short', 'exactly'), ('info_task', 'task mismatch'), ('cutoff', 'before cutoff'),
    ('counter', 'counter'), ('preprocessor', 'preprocessor'),
])
def test_aggregator_refusal(tmp_path, failure, match):
    directory, attempt = make_cell(tmp_path, smoke=True)
    if failure == 'pointer':
        attempt.pointer.unlink()
    elif failure == 'success':
        path = directory / 'eval_info.json'
        data = json.loads(path.read_text())
        data['per_task'][0]['metrics']['successes'].reverse()  # same total, wrong episode order
        path.write_text(json.dumps(data))
    elif failure == 'info_task':
        path = directory / 'eval_info.json'
        data = json.loads(path.read_text())
        data['per_task'][0]['task_id'] = 1
        path.write_text(json.dumps(data))
    elif failure == 'traversal':
        data = json.loads(attempt.pointer.read_text())
        data['attempt_file'] = '../' + data['attempt_file']
        attempt.pointer.write_text(json.dumps(data))
    else:
        mutations = {
            'duplicate': lambda r: r[1].update(state=0),
            'order': lambda r: r.reverse(),
            'pin': lambda r: r[0].update(pin_exact=False),
            'attempt': lambda r: r[0].update(attempt_id='other'),
            'instruction': lambda r: r[0].update(instruction='wrong text'),
            'hit': lambda r: r[0].update(first_hit=[None] * 10),
            'short': lambda r: r.pop(),
            'cutoff': lambda r: r[1].update(steps=299),
            'counter': lambda r: r[1].update(counter_before_pin=1),
            'preprocessor': lambda r: r[0].update(task_seen_by_preprocessor=''),
        }
        mutate_attempt(attempt, mutations[failure])
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        ag.load_cell(directory, 'pi05', 'orig', 0, 2)


def test_extra_chunk_duplicate_refused(tmp_path):
    for task in range(10):
        make_cell(tmp_path, task=task)
    folder = sub.cell_dir(tmp_path, ('pi05', 'orig', 0)).parent
    (folder / 'chunk_0_9').mkdir()
    result = ag.aggregate(tmp_path)
    assert not result['rows']
    assert any('unexpected/duplicate' in str(r) for r in result['incomplete'])


def test_aggregation_cli_stdout(tmp_path):
    import subprocess
    result = subprocess.run([sys.executable, str(SCRATCH / 'aggregate_goal_instruction.py'),
                             '--root', str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 1
    assert set(json.loads(result.stdout)) == {'rows', 'incomplete', 'not_measurable'}
    assert 'complete=0 incomplete=40' in result.stderr


def test_cell_order_and_manifest_quote():
    cells = sub.full_cells()
    assert len(cells) == len(set(cells)) == 400
    assert cells[:10] == [('molmoact2', 'orig', t) for t in range(10)]
    assert cells[10:20] == [('molmoact2', 'wrong', t) for t in range(10)]
    assert cells[20] == ('smolvla_plus', 'orig', 0)
    assert cells[160] == ('molmoact2', 'sfx2', 0)
    assert cells[320] == ('molmoact2', 'empty', 0)
    line = sub.manifest_line(cells[0])
    words = dict(w.split('=', 1) for w in shlex.split(line))
    assert json.loads(words['RENAME_MAP_JSON']) == {'observation.images.image2': 'observation.images.wrist_image'}
    assert words['EVAL_SCRIPT'] == 'eval_goal_instruction.py' and words['EPISODES'] == '50'
    assert words['GOAL_CONDITION'] == 'orig' and words['ARM'] == 'goalinstr_orig'
    assert 'HORIZON' not in words
