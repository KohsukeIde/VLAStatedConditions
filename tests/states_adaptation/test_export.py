"""Export contracts and the parser check against the analysis scripts of this repository."""
import copy
import gzip
import json
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'experiments' / 'states' / 'export'))
sys.path.insert(0, str(REPO / 'experiments' / 'states' / 'scratch'))
from pin_export import (build_payloads, export, json_bytes, row_text, in_scope, campaign_policy_order,
                        load_campaign_policies, write_export)
from pin_parser_gate import gate
from pin_cert_common import atomic_json, sha256, command
from test_wrapper_validation import artifact, work_item

CELLS = (("0", "0"), ("0.04", "0"), ("0.08", "0"), ("0.12", "0"), ("-0.08", "0"), ("0", "-0.08"))
PATHS = dict(vlajepa="vlajepa_official_ckpt", pi0="pi0_official_ckpt", pi05="pi05_libero_ckpt",
             smolvla="smolvla_official_ckpt", smolvla_plus="smolvlap_official_ckpt", xvla="ckpts/xvla")
SHIPPED_TABLE = REPO / 'experiments' / 'states' / 'worklist' / 'campaign_policies.json'


def accepted_artifact(root):
    item = work_item()
    item.update(id='pi0-seed0', campaign='pin_seed3p', seed=0,
                output_dir='outputs/eval/pin_seed3p/pi0_official_ckpt_s0_0.04_0')
    item['argv'] = command(item)
    item, attempt, meta = artifact(root, item)
    atomic_json(attempt.directory / 'pinned_status.json', dict(work_item_id=item['id'],
        campaign=item['campaign'], accepted=True, attempt_id=attempt.id, raw_exit=0, returncode=0))
    return item, attempt, meta


def fixture_item(index, policy='pi05', task=0, seed=0, dx='0', dy='0', horizon=False):
    path = PATHS[policy]
    tag = ('hz10x_t%d' % task if policy == 'xvla' else 'hz10' if task == 0 else 'hz10_t%d' % task) if horizon else (
        ('sup2_t0' if task == 0 else 'sup4_t%d' % task) if policy == 'xvla' else
        ('seedci' if policy in ('pi05', 'vlajepa') else 'seed3p') if task == 0 else 'mt5_t%d' % task)
    fs = path.replace('/', '_')
    return dict(id='fixture-%05d' % index, group='C3' if horizon else 'C2',
        part='state_h10' if horizon else 'state_default', campaign='pin_' + tag,
        policy=policy, policy_path=path, policy_label=path, fs_name=fs, task=task,
        seed=seed, dx=dx, dy=dy, n_episodes=20, nact=10 if horizon else None,
        output_dir='outputs/eval/pin_%s/%s_s%d_%s_%s' % (tag, fs, seed, dx, dy))


def synthetic_results(root, items):
    """A post-validation fixture: each fake receipt has real, hashable files.

    validate_items is independently exercised on full genuine artifacts;
    this fixture makes the 1080-evaluation parser test policy/GPU independent.
    """
    results = []
    for item in items:
        directory = root / item['output_dir']
        directory.mkdir(parents=True, exist_ok=True)
        successes = [((e + item['seed'] + item['task']) % 7 != 0) for e in range(20)]
        records = [dict(work_item_id=item['id'], campaign=item['campaign'], policy=item['policy_label'],
            policy_label=item['policy_label'], task=item['task'], seed=item['seed'], dx=item['dx'], dy=item['dy'],
            bank_state=e, episode=e, success=ok, steps=1 if ok else 280,
            counter_before_pin=0 if e == 0 else e + int(successes[e - 1]), raw_exit=0)
            for e, ok in enumerate(successes)]
        info = {'per_task': [{'task_id': item['task'], 'metrics': {'successes': successes,
                                                        'sum_rewards': list(map(int, successes))}}]}
        (directory / 'eval_info.json').write_bytes(json_bytes(info))
        for name in ('pinned_episodes.final.json', 'pinned_episodes.attempt-1-1.jsonl',
                     'pinned_config.attempt-1-1.json', 'pinned_process.attempt-1-1.json', 'pinned_status.json'):
            (directory / name).write_text('{}\n')
        results.append((item, dict(success=sum(successes) / 20, records=records,
            process={'raw_exit': 0, 'returncode': 0}, meta={'n_action_steps': item['nact'] or 50},
            pointer={'attempt_id': '1-1', 'attempt_file': 'pinned_episodes.attempt-1-1.jsonl'})))
    return results


def synthetic_workspace(tmp_path, items, table=None):
    root, workspace = tmp_path / 'cluster', tmp_path / 'analysis'
    payloads, files, evaluations = build_payloads(root, synthetic_results(root, items), table)
    for relative, data in payloads.items():
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (workspace / 'export_manifest.json').write_bytes(json_bytes(dict(
        schema='pinned.compatibility.v1', mode='pinned', evaluations=evaluations, files=files)))
    return workspace


def update_input_hash(workspace, relative):
    """Simulate an exporter bug: the parser must still reject a self-hashed defect."""
    manifest_path = workspace / 'export_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['files'][relative]['sha256'] = sha256(workspace / relative)
    manifest_path.write_bytes(json_bytes(manifest))


def test_export_revalidates_production_evidence_and_copies_recorded_exit(tmp_path):
    root, workspace = tmp_path / 'cluster', tmp_path / 'analysis'
    item, _, _ = accepted_artifact(root)
    manifest = export(root, [item], workspace, groups=['C2'])
    assert manifest['groups']['C2']['complete']
    assert manifest['evaluations'][0]['raw_exit'] == 0
    assert manifest['evaluations'][0]['tag'] == 'seed3p'
    row = (workspace / 'source/results/seed_3pol_results.txt').read_text()
    assert row == 'policy=pi0_official_ckpt seed=0 dx=0.04 dy=0 | success=1 | exit=0\n'
    with gzip.open(workspace / 'pinned_episodes.jsonl.gz', 'rt') as handle:
        episodes = [json.loads(line) for line in handle]
    assert [r['bank_state'] for r in episodes] == list(range(20))
    assert all(r['raw_exit'] == 0 and r['tag'] == 'seed3p' for r in episodes)
    manifest_doc = json.loads((workspace / 'source/results_seed3p/MANIFEST.json').read_text())
    assert manifest_doc['policies'] == ['pi0_official_ckpt'] and manifest_doc['n_action_steps'] == 'checkpoint_default'
    assert gate(workspace)['passed']


@pytest.mark.parametrize('defect', ['exit', 'hash', 'status', 'missing', 'duplicate'])
def test_export_rejects_bad_artifacts_before_any_input_write(tmp_path, defect):
    root, workspace = tmp_path / 'cluster', tmp_path / 'analysis'
    item, attempt, meta = accepted_artifact(root)
    items = [item]
    if defect == 'exit':
        path = attempt.directory / ('pinned_process.attempt-' + attempt.id + '.json')
        data = json.loads(path.read_text()); data['raw_exit'] = 134
        path.write_bytes(json_bytes(data))
    elif defect == 'hash':
        Path(meta['checkpoint_config']['path']).write_text('{"n_action_steps": 10}')
    elif defect == 'status':
        path = attempt.directory / 'pinned_status.json'
        data = json.loads(path.read_text()); data['attempt_id'] = '9-9'
        path.write_bytes(json_bytes(data))
    elif defect == 'missing':
        attempt.pointer.unlink()
    else:
        items.append(copy.deepcopy(item))
    with pytest.raises(ValueError):
        export(root, items, workspace, groups=['C2'])
    assert not workspace.exists()


def test_no_nonzero_exit_can_be_synthesized():
    with pytest.raises(ValueError, match='process exit'):
        row_text(fixture_item(1), 1, 134)


def test_workspace_may_sit_beside_the_outputs_but_not_replace_them(tmp_path):
    root = tmp_path / 'cluster'
    item, _, _ = accepted_artifact(root)
    export(root, [item], root / 'export', groups=['C2'])
    assert (root / 'export' / 'export_manifest.json').is_file()
    for forbidden in ('outputs', 'results_seed3p'):
        with pytest.raises(ValueError, match='live artifact'):
            export(root, [item], root / forbidden, groups=['C2'])


def test_full_c2_all_consumers_cover_1080_evals_once(tmp_path):
    items = []
    for task in range(10):
        for policy in PATHS:
            for seed in range(3):
                for dx, dy in CELLS:
                    items.append(fixture_item(len(items), policy, task, seed, dx, dy))
    workspace = synthetic_workspace(tmp_path, items)
    report = gate(workspace)
    assert report['passed'] and report['evaluations'] == 1080 and report['episodes'] == 21600
    assert any(c['consumer'].startswith('X-VLA load_rate_matrices') and c['evaluations'] == 1080
               for c in report['checks'])
    assert any(c['consumer'] == 'make_state_cluster_inversion.load_episode_tensors' and
               c['evaluations'] == 900 for c in report['checks'])


@pytest.mark.parametrize('defect', ['duplicate_xvla', 'duplicate_horizon', 'wrong_rate', 'missing_episode',
                                  'duplicate_episode', 'bank_state', 'extra_campaign_row'])
def test_gate_fails_self_hashed_parser_loss_or_duplicates(tmp_path, defect):
    items = [fixture_item(0), fixture_item(1, 'xvla'), fixture_item(2, horizon=True)]
    workspace = synthetic_workspace(tmp_path, items)
    if defect in ('duplicate_xvla', 'duplicate_horizon'):
        relative = 'source/results/' + ('xvla_support_rows.txt' if defect == 'duplicate_xvla' else 'horizon10_rows.txt')
        path = workspace / relative
        path.write_text(path.read_text() * 2)
    elif defect == 'wrong_rate':
        relative = 'source/results/seed_ci_results.txt'
        path = workspace / relative
        path.write_text(path.read_text().replace('success=0.85', 'success=0.8'))
    elif defect in ('missing_episode', 'duplicate_episode'):
        relative = 'source/results_agg/harvest.csv'
        path = workspace / relative
        lines = path.read_text().splitlines(keepends=True)
        if defect == 'missing_episode':
            lines.pop(1)
        else:
            lines.append(lines[1])
        path.write_text(''.join(lines))
    elif defect == 'bank_state':
        relative = 'source/results/certification_episodes_2026-09-06.csv'
        path = workspace / relative
        lines = path.read_text().splitlines(keepends=True)
        fields = lines[1].split(','); fields[-2] = '19'
        lines[1] = ','.join(fields)
        path.write_text(''.join(lines))
    else:
        relative = 'source/results_seedci/rows_pinned.txt'
        path = workspace / relative
        path.write_text(path.read_text() * 2)
    update_input_hash(workspace, relative)
    with pytest.raises((ValueError, RuntimeError)):
        gate(workspace)


def test_group_selection_and_scope_exclude_unrequested_grid(tmp_path):
    item, _, _ = accepted_artifact(tmp_path / 'cluster')
    fieldmap = dict(item, id='ignored-grid', group='BREADTH', part='fieldmap', campaign='pin_fieldmap',
                    output_dir=item['output_dir'] + '_ignored')
    manifest = export(tmp_path / 'cluster', [item, fieldmap], tmp_path / 'analysis', ['C2'])
    assert len(manifest['scoped_out']) == 1
    assert manifest['groups']['BREADTH']['expected'] == 0
    assert not in_scope(fieldmap)


def test_reexport_removes_stale_gate_and_exporter_owned_inputs(tmp_path):
    root, workspace = tmp_path / 'cluster', tmp_path / 'analysis'
    item, _, _ = accepted_artifact(root)
    export(root, [item], workspace, ['C2'])
    (workspace / 'parser_gate.json').write_text('{"passed": true}')
    export(root, [item], workspace, ['C2'])
    assert not (workspace / 'parser_gate.json').exists()


def zero_update_items(paths):
    items = []
    for tag in ('zu_t0_h5', 'zubench_t0_h5'):
        seeds = list(range(3, 10)) if tag.startswith('zubench') else [0, 1, 2]
        cells = [('0', '0')] if tag.startswith('zubench') else CELLS
        for policy in reversed(paths):  # neither alphabetical nor work-list order is the manifest order
            for seed in seeds:
                for dx, dy in cells:
                    item = fixture_item(len(items), seed=seed, dx=dx, dy=dy)
                    fs = policy.replace('/', '_')
                    item.update(group='C4', part='zero_update', campaign='pin_' + tag,
                        policy_path=policy, policy_label=policy, fs_name=fs, nact=5,
                        output_dir='outputs/eval/pin_%s/%s_s%d_%s_%s' % (tag, fs, seed, dx, dy))
                    items.append(item)
    return items


@pytest.mark.parametrize('tamper_policy_order', [False, True])
def test_campaign_table_gives_the_zero_update_analyzer_its_policy_order(tmp_path, tamper_policy_order):
    paths = ['pi05_libero_ckpt', 'zu_ckpts/t0_Z10', 'zu_ckpts/t0_Z01', 'zu_ckpts/t0_Z11', 'zu_ckpts/Z00rot0']
    table = {'zu_t0_h5': paths, 'zubench_t0_h5': paths}
    workspace = synthetic_workspace(tmp_path, zero_update_items(paths), table)
    relative = 'source/results_zu_t0_h5/MANIFEST.json'
    document = json.loads((workspace / relative).read_text())
    assert document['policies'] == paths and document['n_action_steps'] == '5'
    if tamper_policy_order:
        document['policies'] = sorted(document['policies'])
        (workspace / relative).write_bytes(json_bytes(document))
        update_input_hash(workspace, relative)
        with pytest.raises(ValueError, match='expected n_action_steps'):
            gate(workspace)
    else:
        report = gate(workspace)
        assert any(c['consumer'] == 'analyze_zero_update.campaign_manifests' and c['campaigns'] == 2
                   for c in report['checks'])


def test_without_a_table_the_work_list_order_is_used_and_the_analyzer_notices(tmp_path):
    paths = ['pi05_libero_ckpt', 'zu_ckpts/t0_Z10', 'zu_ckpts/t0_Z01', 'zu_ckpts/t0_Z11', 'zu_ckpts/Z00rot0']
    workspace = synthetic_workspace(tmp_path, zero_update_items(paths), None)
    document = json.loads((workspace / 'source/results_zu_t0_h5/MANIFEST.json').read_text())
    assert document['policies'] == list(reversed(paths))
    with pytest.raises(ValueError, match='expected n_action_steps'):
        gate(workspace)


def test_campaign_policy_order_rules(tmp_path):
    table = {'zu_t0_h5': ['a', 'b', 'c']}
    assert campaign_policy_order('zu_t0_h5', ['c', 'a'], table) == ['a', 'c']
    assert campaign_policy_order('zu_t0_h5', ['c', 'a'], None) == ['c', 'a']
    with pytest.raises(ValueError, match='missing from the policy-order table'):
        campaign_policy_order('other', ['a'], table)
    with pytest.raises(ValueError, match='does not list'):
        campaign_policy_order('zu_t0_h5', ['a', 'd'], table)
    path = tmp_path / 'table.json'
    path.write_text(json.dumps({'x': ['a', 'a']}))
    with pytest.raises(ValueError, match='distinct'):
        load_campaign_policies(path)


def test_shipped_campaign_table_covers_the_shipped_work_list():
    table = load_campaign_policies(SHIPPED_TABLE)
    with gzip.open(REPO / 'experiments' / 'states' / 'worklist' / 'pc_worklist.jsonl.gz', 'rt') as handle:
        items = [json.loads(line) for line in handle]
    assert len(items) == 7251 and len({i['id'] for i in items}) == 7251
    by_tag = {}
    for item in items:
        assert set(item['env']) == {'RS_DX', 'RS_DY', 'RS_TASK', 'RS_IDX'}
        assert 'source' not in item and item['argv'] == command(item)
        by_tag.setdefault(item['campaign'][len('pin_'):], set()).add(item['policy_path'])
    assert set(by_tag) == set(table)
    for tag, policies in by_tag.items():
        assert set(table[tag]) == policies
    for task in (0, 5, 8):
        assert table['zu_t%d_h5' % task] == ['pi05_libero_ckpt', 'zu_ckpts/t%d_Z10' % task, 'zu_ckpts/t%d_Z01' % task,
                                             'zu_ckpts/t%d_Z11' % task, 'zu_ckpts/Z00rot0']


def test_write_export_reports_part_completeness(tmp_path):
    root = tmp_path / 'cluster'
    items = [fixture_item(0), fixture_item(1, horizon=True)]
    results = synthetic_results(root, items[:1])
    manifest = write_export(root, items, results, tmp_path / 'analysis', groups=('C2',))
    assert manifest['groups']['C2']['complete'] and not manifest['groups']['C3']['complete']
    assert manifest['parts']['state_default']['complete'] and not manifest['parts']['state_h10']['complete']
