"""Strict artifact acceptance and loaded-argument rejection without GPU imports."""
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments' / 'states' / 'scratch'))
from eval_pinned_cert import Attempt, EpisodeRecorder, resolved_expected, wrap_make_policy
from pin_cert_common import atomic_json, digest, eval_dir, file_record, validate_item
from pin_cert_validate import aggregate, smoke_effective_item, validate_eval, validate_smoke


def work_item(smoke=False):
    campaign = 'pinsmoke_test' if smoke else 'pin_test'
    item = dict(id='test', campaign=campaign, group='C2', part='state_default',
                policy='pi0', policy_label='pi0_official_ckpt', fs_name='pi0_official_ckpt',
                policy_path='pi0_official_ckpt', task=0, dx='0.04', dy='0', seed=9,
                n_episodes=2 if smoke else 20, nact=None,
                expected=dict(dtype='float32', rename_map={}, control_mode='relative', n_action_steps=50),
                env=dict(RS_DX='0.04', RS_DY='0', RS_TASK='0', RS_IDX='10'),
                output_dir='outputs/eval/' + campaign + '/pi0_s9_0.04_0')
    item['argv'] = ['--policy.path=pi0_official_ckpt', '--policy.device=cuda', '--env.type=libero',
                    '--env.task=libero_object', '--env.task_ids=[0]', '--eval.n_episodes=' + str(item['n_episodes']),
                    '--eval.batch_size=1', '--seed=9', '--output_dir=' + item['output_dir']]
    return item


def artifact(root, item=None, cap=False):
    item = item or work_item()
    root = Path(root)
    directory = eval_dir(root, item)
    checkpoint = root / item['policy_path'] / 'config.json'
    atomic_json(checkpoint, {'n_action_steps': 50, 'dtype': 'float32'})
    source = root / 'fake_lerobot.py'
    source.write_text('# hashed route fixture\n')
    process_started = time.time()
    attempt = Attempt(directory, item)
    meta = dict(attempt_id=attempt.id, work_item_id=item['id'], work_item=copy.deepcopy(item),
                work_item_sha256=digest(item), loaded_argument_check=True, resolved_expected=item['expected'],
                effective_dtype='float32', env=item['env'], argv=item['argv'], rs_env=item['env'],
                policy_path=str(checkpoint.parent), checkpoint_config=file_record(checkpoint),
                lerobot_files={name: file_record(source) for name in ('lerobot.envs.libero',
                    'lerobot.envs.configs', 'lerobot.envs.factory', 'lerobot.envs.utils', 'lerobot.scripts.lerobot_eval')},
                **item['expected'])
    rec = EpisodeRecorder(attempt, item, meta)
    success = not cap
    for e in range(item['n_episodes']):
        rec.begin(item['seed'] + e, 0 if e == 0 else e + int(success))
        rec.verify_pin(np.array([e]), np.array([e]))
        rec.settled()
        for _ in range(280 if cap else 1):
            rec.action()
        rec.finish_step(success)
    rec.assert_closed(item['n_episodes'])
    atomic_json(directory / 'eval_info.json', {'per_task': [{'task_id': 0, 'task_group': 'libero_object',
        'metrics': {'successes': [success] * item['n_episodes'], 'sum_rewards': [int(success)] * item['n_episodes']}}]})
    meta['eval_info'] = file_record(directory / 'eval_info.json')
    atomic_json(directory / ('pinned_config.attempt-' + attempt.id + '.json'), meta)
    attempt.publish(eval_info_sha256=meta['eval_info']['sha256'])
    atomic_json(directory / ('pinned_process.attempt-' + attempt.id + '.json'), {
        'attempt_id': attempt.id, 'work_item_id': item['id'], 'raw_exit': 0, 'returncode': 0,
        'started_at': process_started, 'finished_at': time.time()})
    return item, attempt, meta


def test_production_accepts_exact_order_and_binary_reward_equivalence(tmp_path):
    item, attempt, _ = artifact(tmp_path)
    result = validate_eval(tmp_path, item)
    assert len(result['records']) == 20
    assert result['success'] == 1
    assert result['records'][19]['passed_seed'] == 28
    assert result['pointer']['attempt_id'] == attempt.id


@pytest.mark.parametrize('defect', ['duplicate', 'pin', 'counter', 'success', 'short', 'steps',
                                  'failed_short', 'finalise', 'elapsed', 'seed', 'attempt'])
def test_reject_bad_episode_artifact(tmp_path, defect):
    item, attempt, _ = artifact(tmp_path)
    records = copy.deepcopy(attempt.records)
    if defect == 'duplicate': records[1]['bank_state'] = 0
    elif defect == 'pin': records[0]['pin_exact'] = False
    elif defect == 'counter': records[1]['counter_before_pin'] = 1
    elif defect == 'success': records[-1]['success'] = False
    elif defect == 'short': records.pop()
    elif defect == 'steps': records[0]['steps'] = 281
    elif defect == 'failed_short': records[-1]['success'] = False; records[-1]['steps'] = 279
    elif defect == 'finalise': records[0]['finalise_count'] = 2
    elif defect == 'elapsed': records[0]['elapsed_s'] = -1
    elif defect == 'seed': records[0]['passed_seed'] = 0
    elif defect == 'attempt': records[0]['attempt_id'] = '1-1'
    attempt.path.write_text(''.join(json.dumps(r) + '\n' for r in records))
    with pytest.raises(ValueError): validate_eval(tmp_path, item)


@pytest.mark.parametrize('defect', ['exit', 'config', 'hash', 'stale_info', 'pointer', 'reward', 'loaded_flag'])
def test_reject_bad_eval_evidence(tmp_path, defect):
    item, attempt, meta = artifact(tmp_path)
    if defect == 'exit':
        path = attempt.directory / ('pinned_process.attempt-' + attempt.id + '.json')
        payload = json.loads(path.read_text()); payload.update(raw_exit=134, returncode=-6)
    elif defect in ('config', 'loaded_flag'):
        path = attempt.directory / ('pinned_config.attempt-' + attempt.id + '.json')
        payload = meta
        if defect == 'config': payload['n_action_steps'] = 10
        else: payload['loaded_argument_check'] = False
    elif defect == 'hash':
        Path(meta['checkpoint_config']['path']).write_text('{"dtype":"bfloat16"}')
        with pytest.raises(ValueError): validate_eval(tmp_path, item)
        return
    elif defect == 'pointer':
        path = attempt.pointer; payload = json.loads(path.read_text()); payload['attempt_file'] = '../evil'
    else:
        path = attempt.directory / 'eval_info.json'; payload = json.loads(path.read_text())
        payload['per_task'][0]['metrics']['sum_rewards'][0] = 0
    atomic_json(path, payload)
    if defect == 'reward':
        meta['eval_info'] = file_record(path)
        atomic_json(attempt.directory / ('pinned_config.attempt-' + attempt.id + '.json'), meta)
        pointer = json.loads(attempt.pointer.read_text()); pointer['eval_info_sha256'] = meta['eval_info']['sha256']
        atomic_json(attempt.pointer, pointer)
    with pytest.raises(ValueError): validate_eval(tmp_path, item)


def test_clean_exit_mandatory_even_when_full_artifact_exists(tmp_path):
    item, attempt, _ = artifact(tmp_path)
    (attempt.directory / ('pinned_process.attempt-' + attempt.id + '.json')).unlink()
    assert validate_eval(tmp_path, item, require_exit=False)['success'] == 1
    with pytest.raises(FileNotFoundError): validate_eval(tmp_path, item)


def test_smoke_requires_failure_at_280_not_success_at_cap(tmp_path):
    item, _, _ = artifact(tmp_path, dict(work_item(True), smoke_require_cap=True))
    report = validate_smoke(tmp_path, [item])
    assert not report['passed'] and report['extend_required'] == ['test']
    item, _, _ = artifact(tmp_path, item, cap=True)
    assert validate_smoke(tmp_path, [item])['passed']


def test_incomplete_group_never_reports_complete_rate(tmp_path):
    item, _, _ = artifact(tmp_path)
    absent = dict(item, id='absent', output_dir=item['output_dir'] + 'missing')
    result = aggregate(tmp_path, [item, absent])
    assert not result['passed']
    assert result['policies'][0]['success_pct'] is None
    assert result['policies'][0]['validated_success_pct'] == 100


@dataclass
class PolicyConfig:
    pretrained_path: str
    dtype: str = 'float32'
    n_action_steps: int = 50


@pytest.mark.parametrize('field,value', [('dtype','bfloat16'), ('n_action_steps',10), ('rename_map',{'x':'y'}),
                                        ('control_mode','absolute')])
def test_loaded_policy_mismatch_is_hard_error(tmp_path, field, value):
    item = work_item()
    cfg = PolicyConfig(str(tmp_path))
    metadata = {'policy_path': str(tmp_path), 'control_mode': 'relative'}
    kwargs = dict(cfg=cfg, rename_map={})
    if field == 'rename_map': kwargs['rename_map'] = value
    elif field == 'control_mode': metadata[field] = value
    else: setattr(cfg, field, value)
    def factory(cfg, rename_map=None):
        return SimpleNamespace(config=cfg, parameters=lambda: [])
    wrapped = wrap_make_policy(factory, item, metadata, {'dtype':'float32', 'n_action_steps':50}, lambda: None)
    with pytest.raises(ValueError, match='loaded arguments'): wrapped(**kwargs)


def test_defaults_resolve_independently_of_mutated_loaded_config():
    item = work_item(); item['expected'].update(dtype='checkpoint_default', n_action_steps='checkpoint_default')
    result = resolved_expected(item, {'n_action_steps':50}, PolicyConfig('unused', dtype='bfloat16'))
    assert result['dtype'] == 'float32' and result['n_action_steps'] == 50


def test_exact_pin_rejects_different_array_and_duplicate_call(tmp_path):
    item = work_item()
    attempt = Attempt(tmp_path, item)
    rec = EpisodeRecorder(attempt, item, {'n_action_steps':50})
    rec.begin(9, 0)
    with pytest.raises(ValueError): rec.verify_pin(np.array([0]), np.array([1]))
    attempt.abort()


def test_offset_rejects_absolute_seed_as_bank_index(tmp_path):
    item = work_item()
    attempt = Attempt(tmp_path, item)
    rec = EpisodeRecorder(attempt, item, {'n_action_steps':50})
    with pytest.raises(ValueError): rec.begin(0, 0)
    rec.begin(9, 0)
    assert rec.pin_expected == 0
    attempt.abort()


def test_item_refuses_population_or_async_override():
    item = work_item()
    validate_item(item)
    item['argv'].append('--eval.use_async_envs=true')
    with pytest.raises(ValueError): validate_item(item)


def test_success_on_last_action_finalises_once(tmp_path):
    item = work_item()
    attempt = Attempt(tmp_path, item)
    rec = EpisodeRecorder(attempt, item, {'n_action_steps': 50})
    rec.begin(9, 0)
    rec.verify_pin(np.array([0]), np.array([0]))
    rec.settled()
    for step in range(280):
        rec.action()
        rec.finish_step(step == 279, terminated=step == 279)
    assert len(attempt.records) == 1
    assert attempt.records[0]['success'] is True
    assert attempt.records[0]['steps'] == 280
    assert attempt.records[0]['finalise_count'] == 1
    rec.assert_closed(1)
    with pytest.raises(ValueError): rec.finish_step(True)
    attempt.abort()


def test_smoke_extension_pointer_selects_preserved_clean_artifact(tmp_path):
    from pin_cert_runner import extension
    base, original, _ = artifact(tmp_path, dict(work_item(True), smoke_require_cap=True))
    extended = extension(base, 4)
    artifact(tmp_path, extended, cap=True)
    atomic_json(original.directory / 'smoke_item.final.json', {'item': extended})
    assert smoke_effective_item(tmp_path, base) == extended
    report = validate_smoke(tmp_path, [base])
    assert report['passed'] and report['items'][0]['episodes'] == 4
    assert validate_eval(tmp_path, base)['success'] == 1  # original was preserved
    extended['expected']['dtype'] = 'bfloat16'
    atomic_json(original.directory / 'smoke_item.final.json', {'item': extended})
    assert not validate_smoke(tmp_path, [base])['passed']
