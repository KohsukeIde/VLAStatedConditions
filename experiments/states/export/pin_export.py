#!/usr/bin/env python3
"""Revalidate accepted evaluations and export an isolated analysis workspace.

Every selected work item is revalidated (episode records, pins, ordered successes, clean
process exit) before anything is written. The workspace holds the inputs the analysis
scripts read: row files, per-evaluation eval_info.json copies, campaign manifests, the
episode harvest CSV and one gzipped file with every pinned episode.

Run it on the machine that ran the evaluations: validation rechecks the recorded absolute
checkpoint and LeRobot source paths byte for byte.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PART_A = HERE.parent / 'scratch'
sys.path.insert(0, str(PART_A))
from pin_cert_common import campaign_tag, digest, eval_dir, read_jsonl, require, sha256
from pin_cert_validate import validate_eval

GROUPS = ('C2', 'C3', 'C4', 'BREADTH')
STATE_FILES = ('seed_ci_results.txt', 'seed_vjepa_results.txt',
               'seed_3pol_results.txt', 'seed_smol_results.txt')
XVLA_ROWS = 'xvla_support_rows.txt'
H10_ROWS = 'horizon10_rows.txt'
H5_ROWS = 'horizon5_pi05_rows.txt'
EPISODE_FIELDS = ('campaign', 'policy', 'seed', 'dx', 'dy', 'episode', 'success')
CLUSTER_FIELDS = ('campaign', 'task', 'policy', 'seed', 'dx', 'dy', 'episode',
                  'success', 'block_len', 'bank_state', 'work_item_id')
DISPLAY = {'vlajepa': 'VLA-JEPA', 'pi05': 'pi0.5', 'pi0': 'pi0',
           'smolvla': 'SmolVLA', 'smolvla_plus': 'SmolVLA+', 'xvla': 'X-VLA'}
EVALUATION_KEYS = ('id', 'group', 'part', 'campaign', 'policy', 'policy_label', 'policy_path',
                   'fs_name', 'task', 'dx', 'dy', 'seed', 'n_episodes', 'output_dir')


def canonical_label(item):
    if item['task'] == 0 and item['policy'] in ('pi05', 'vlajepa'):
        return {'pi05': 'pi05', 'vlajepa': 'vjepa'}[item['policy']]
    return item['policy_path']


def state_filename(item):
    if item['task']:
        return 'mt5_t%d_results.txt' % item['task']
    if item['policy'] == 'vlajepa':
        return 'seed_vjepa_results.txt'
    if item['policy'] == 'pi05':
        return 'seed_ci_results.txt'
    if item['policy'] == 'smolvla':
        return 'seed_smol_results.txt'
    return 'seed_3pol_results.txt'


def row_text(item, success, raw_exit, label=None, task_prefix=False):
    require(raw_exit == 0, 'accepted-attempt process exit must be zero')
    prefix = 'task=%d ' % item['task'] if task_prefix else ''
    return prefix + 'policy=%s seed=%d dx=%s dy=%s | success=%.12g | exit=%d\n' % (
        label or item['policy_path'], item['seed'], item['dx'], item['dy'], success, raw_exit)


def csv_bytes(fields, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def _safe_tag(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.-]+', value),
            'unsafe campaign tag: %r' % value)
    return value


def in_scope(item):
    return item.get('part') not in ('fieldmap', 'dense_grid')


def load_campaign_policies(path):
    """The policy order of every campaign, as its manifest lists them: {tag: [policy_path, ...]}."""
    table = json.loads(Path(path).read_text())
    require(isinstance(table, dict) and all(
        isinstance(v, list) and all(isinstance(p, str) for p in v) and len(v) == len(set(v))
        for v in table.values()), 'campaign policy table must map tags to lists of distinct policies')
    return table


def campaign_policy_order(tag, worklist_order, table=None):
    """The campaign's policies in manifest order, restricted to the exported ones.

    The zero-update analyzer compares a campaign's policy list as an ordered list, so the
    order is part of the shipped campaign definition (campaign_policies.json). Without a
    table the order of first appearance in the work list is used.
    """
    wanted = list(worklist_order)
    if table is None:
        return wanted
    require(tag in table, 'campaign missing from the policy-order table: ' + tag)
    missing = [policy for policy in wanted if policy not in table[tag]]
    require(not missing, 'policy-order table does not list %s for campaign %s' % (missing, tag))
    return [policy for policy in table[tag] if policy in set(wanted)]


def validate_items(root, items, groups, parts=None):
    """Validate all selected work items before writing any analysis input."""
    require(items, 'empty work list')
    require(len({i['id'] for i in items}) == len(items), 'duplicate work-item ids')
    require(len({i['output_dir'] for i in items}) == len(items), 'duplicate evaluation output paths')
    require(all(i['group'] in GROUPS for i in items), 'unknown work-list group')
    selected = [i for i in items if in_scope(i) and i['group'] in groups and
                (not parts or i['group'] != 'BREADTH' or i['part'] in parts)]
    require(selected, 'no evaluations in selected groups')
    require(all(any(i['group'] == g for i in selected) for g in groups),
            'selected group absent from work list')
    results, errors = [], []
    for item in selected:
        try:
            require(item['n_episodes'] == 20 and not item['campaign'].startswith('pinsmoke_'),
                    'only production 20-episode evaluations may be exported')
            _safe_tag(campaign_tag(item))
            require('/' not in item['fs_name'] and '..' not in item['fs_name'], 'unsafe fs_name')
            result = validate_eval(root, item, require_exit=True)
            status_path = eval_dir(root, item) / 'pinned_status.json'
            status = json.loads(status_path.read_text())
            require(status['accepted'] is True and status['work_item_id'] == item['id'] and
                    status['campaign'] == item['campaign'] and
                    status['attempt_id'] == result['pointer']['attempt_id'] and
                    status['raw_exit'] == result['process']['raw_exit'] == 0 and
                    status['returncode'] == result['process']['returncode'] == 0,
                    'runner status does not accept the published attempt')
            results.append((item, result))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append({'id': item['id'], 'error': str(exc)})
    require(not errors, 'EXPORT INCOMPLETE: %d invalid/missing evaluations:\n%s' % (
        len(errors), json.dumps(errors, indent=2)))
    return results


def build_payloads(root, results, campaign_policies=None):
    """Return all files and an explicit per-evaluation identity ledger."""
    payloads, files = {}, {}
    lines, line_ids = defaultdict(list), defaultdict(list)
    harvest, state_episodes, xvla_episodes, reference_episodes, all_episodes = [], [], [], [], []
    harvest_ids, state_ids, xvla_ids, reference_ids = [], [], [], []
    evaluations, campaigns = [], defaultdict(list)
    worklist_policies = defaultdict(dict)
    for item, _ in results:
        worklist_policies[campaign_tag(item)].setdefault(item['policy_path'], None)

    def put(path, data, kind, ids):
        require(path not in payloads, 'duplicate export destination: ' + path)
        payloads[path] = data
        files[path] = {'sha256': hashlib.sha256(data).hexdigest(), 'kind': kind,
                       'eval_ids': list(ids)}

    def addrow(path, item, result, label=None, prefix=False):
        lines[path].append(row_text(item, result['success'], result['process']['raw_exit'], label, prefix))
        line_ids[path].append(item['id'])

    for name in STATE_FILES:
        lines['source/results/' + name] = []
    for task in range(1, 10):
        lines['source/results/mt5_t%d_results.txt' % task] = []
    for name in (XVLA_ROWS, H10_ROWS):
        lines['source/results/' + name] = []

    for item, result in sorted(results, key=lambda pair: pair[0]['id']):
        ident, tag = item['id'], campaign_tag(item)
        raw_exit = result['process']['raw_exit']
        campaigns[tag].append((item, result))
        addrow('source/results_%s/rows_pinned.txt' % tag, item, result)
        canonical_dir = 'source/outputs/eval/%s/%s_s%d_%s_%s' % (
            tag, item['fs_name'], item['seed'], item['dx'], item['dy'])
        info = eval_dir(root, item) / 'eval_info.json'
        put(canonical_dir + '/eval_info.json', info.read_bytes(), 'accepted_eval_info', [ident])
        if item['group'] == 'C2':
            if item['policy'] == 'xvla':
                addrow('source/results/' + XVLA_ROWS, item, result, prefix=True)
                xvla_ids.append(ident)
            else:
                addrow('source/results/' + state_filename(item), item, result,
                       canonical_label(item), bool(item['task']))
                state_ids.append(ident)
        if item['part'] == 'state_h10':
            addrow('source/results/' + H10_ROWS, item, result, prefix=True)
        if item['part'] == 'state_h5_pi05':
            addrow('source/results/' + H5_ROWS, item, result, prefix=True)
        harvest_ids.append(ident)
        if item['group'] == 'C2' and item['policy'] == 'vlajepa':
            reference_ids.append(ident)
        for record in result['records']:
            outcome = int(record['success'])
            harvest.append(dict(campaign=tag, policy=item['fs_name'], seed=item['seed'],
                dx=item['dx'], dy=item['dy'], episode=record['bank_state'], success=outcome))
            if item['group'] == 'C2':
                cluster = dict(campaign=tag, task=item['task'], policy=canonical_label(item),
                    seed=item['seed'], dx=item['dx'], dy=item['dy'], episode=record['bank_state'],
                    success=outcome, block_len=20, bank_state=record['bank_state'], work_item_id=ident)
                (xvla_episodes if item['policy'] == 'xvla' else state_episodes).append(cluster)
                if item['policy'] == 'vlajepa':
                    reference_episodes.append(dict(campaign='mt5',
                        policy='t%d_vlajepa_official_ckpt' % item['task'], seed=item['seed'],
                        dx=item['dx'], dy=item['dy'], episode=record['bank_state'], success=outcome))
            all_episodes.append(dict(record, tag=tag, group=item['group'], part=item['part'],
                                     raw_exit=raw_exit, returncode=result['process']['returncode']))
        evaluation = {k: item[k] for k in EVALUATION_KEYS}
        evaluation.update(tag=tag, success=result['success'],
            successes=sum(r['success'] for r in result['records']),
            raw_exit=raw_exit, accepted_attempt=result['pointer']['attempt_id'],
            ordered_successes=[int(r['success']) for r in result['records']],
            n_action_steps=result['meta']['n_action_steps'], work_item_sha256=digest(item),
            canonical_eval_info=canonical_dir + '/eval_info.json',
            validation_evidence={p.name: sha256(p) for p in (
                eval_dir(root, item) / 'pinned_episodes.final.json',
                eval_dir(root, item) / result['pointer']['attempt_file'],
                eval_dir(root, item) / ('pinned_config.attempt-' + result['pointer']['attempt_id'] + '.json'),
                eval_dir(root, item) / ('pinned_process.attempt-' + result['pointer']['attempt_id'] + '.json'),
                eval_dir(root, item) / 'pinned_status.json', info)})
        evaluations.append(evaluation)

    for path, content in lines.items():
        put(path, ''.join(content).encode(), 'rows', line_ids[path])
    put('source/results_agg/harvest.csv', csv_bytes(EPISODE_FIELDS, harvest), 'harvest_csv', harvest_ids)
    put('source/results/certification_episodes_2026-09-06.csv', csv_bytes(CLUSTER_FIELDS, state_episodes),
        'state_episode_csv', state_ids)
    put('source/results/xvla_episodes.csv', csv_bytes(CLUSTER_FIELDS, xvla_episodes), 'xvla_episode_csv', xvla_ids)
    put('source/results/episodes_final_20260830.csv', csv_bytes(EPISODE_FIELDS, reference_episodes),
        'mask_episode_crosscheck_csv', reference_ids)
    stream = io.BytesIO()
    with gzip.GzipFile(fileobj=stream, mode='wb', filename='', mtime=0) as gz:
        for record in all_episodes:
            gz.write((json.dumps(record, sort_keys=True, separators=(',', ':')) + '\n').encode())
    put('pinned_episodes.jsonl.gz', stream.getvalue(), 'all_pinned_episodes', harvest_ids)

    for tag, pairs in campaigns.items():
        items = [i for i, _ in pairs]
        horizons = {i['nact'] if i['nact'] is not None else 'checkpoint_default' for i in items}
        require(len(horizons) == 1, 'campaign has mixed horizon overrides: ' + tag)
        tasks = {i['task'] for i in items}
        require(len(tasks) == 1, 'campaign has mixed tasks: ' + tag)
        seeds = sorted({i['seed'] for i in items})
        cells = sorted({(i['dx'], i['dy']) for i in items}, key=lambda c: tuple(map(float, c)))
        policies = campaign_policy_order(tag, worklist_policies[tag], campaign_policies)
        # A selected group can contain only some arms of a campaign. This is
        # explicit in the manifest; downstream still checks its required arms.
        require(len(items) == len(seeds) * len(cells) * len(policies),
                'selected campaign is not a complete policy x seed x cell block: ' + tag)
        manifest = dict(tag=tag, suite='libero_object', task_id=next(iter(tasks)), rs_idx=10,
            policies=policies, seeds=seeds, cells=[list(map(float, c)) for c in cells],
            episodes_per_cell=20, n_action_steps=str(next(iter(horizons))), total_evals=len(items),
            pinned_export={'schema': 'pinned.compatibility.v1', 'source_campaign': 'pin_' + tag,
                'eval_ids': [i['id'] for i in items], 'bank_states': list(range(20)),
                'accepted_process_exit': 0, 'source': 'validated work items and accepted attempts'})
        put('source/results_%s/MANIFEST.json' % tag, json_bytes(manifest), 'campaign_manifest', [i['id'] for i in items])
    return payloads, files, evaluations


def check_workspace(root, workspace):
    root, workspace = Path(root).resolve(), Path(workspace).resolve()
    require(root != workspace and workspace not in root.parents,
            'workspace must be separate from the live artifact root')
    if root in workspace.parents:
        first = workspace.relative_to(root).parts[0]
        require(first != 'outputs' and not first.startswith('results'),
                'workspace cannot replace live artifact directories')
    return root, workspace


def write_export(root, items, results, workspace, groups=GROUPS, breadth_parts=None, campaign_policies=None):
    """Write the analysis inputs for validated (item, result) pairs and return the manifest."""
    root, workspace = check_workspace(root, workspace)
    payloads, files, evaluations = build_payloads(root, results, campaign_policies)
    expected = Counter(i['group'] for i in items if in_scope(i))
    exported = Counter(i['group'] for i, _ in results)
    group_status = {g: {'expected': expected[g], 'validated': exported[g],
                        'complete': bool(expected[g]) and exported[g] == expected[g],
                        'selected': g in groups} for g in GROUPS}
    manifest = dict(schema='pinned.compatibility.v1', mode='pinned', artifact_root=str(root),
        worklist_sha256=digest(items), validator={'path': str(PART_A / 'pin_cert_validate.py'),
        'sha256': sha256(PART_A / 'pin_cert_validate.py'), 'require_exit': True,
        'absolute_source_hashes_rechecked': True}, groups=group_status,
        evaluations=evaluations, files=files, episodes=sum(i['n_episodes'] for i, _ in results),
        parts={part: {'expected': sum(i['part'] == part and in_scope(i) for i in items),
                      'validated': sum(i['part'] == part for i, _ in results),
                      'complete': sum(i['part'] == part and in_scope(i) for i in items) ==
                                  sum(i['part'] == part for i, _ in results)}
               for part in sorted({i['part'] for i in items if in_scope(i)})},
        scoped_out=[{'id': i['id'], 'reason': 'part outside the reported scope'}
                    for i in items if not in_scope(i)],
        breadth_parts=list(breadth_parts) if breadth_parts else None,
        campaign_policy_order='campaign table' if campaign_policies is not None else 'work-list order',
        notes=['All accepted evaluations revalidated by validate_eval.',
               'Campaign row files contain pinned outcomes only.'])
    workspace.mkdir(parents=True, exist_ok=True)
    old_manifest = workspace / 'export_manifest.json'
    old = json.loads(old_manifest.read_text()) if old_manifest.exists() else {}
    # Only exporter-owned input paths are replaced. Analysis outputs written next to
    # them are managed by the analysis driver.
    with tempfile.TemporaryDirectory(prefix='.pin-export-', dir=str(workspace)) as temporary:
        stage = Path(temporary)
        for relative, data in payloads.items():
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        for relative in old.get('files', {}):
            if relative not in payloads:
                target = workspace / relative
                require(workspace in target.resolve().parents, 'unsafe old manifest path')
                target.unlink(missing_ok=True)
        for relative in payloads:
            target = workspace / relative
            require(workspace in target.resolve().parents, 'destination symlink escapes isolated workspace')
            target.parent.mkdir(parents=True, exist_ok=True)
            (stage / relative).replace(target)
        (stage / 'export_manifest.json').write_bytes(json_bytes(manifest))
        (stage / 'export_manifest.json').replace(old_manifest)
    (workspace / 'parser_gate.json').unlink(missing_ok=True)
    return manifest


def export(root, items, workspace, groups=GROUPS, breadth_parts=None, campaign_policies=None):
    root, workspace = check_workspace(root, workspace)
    groups = tuple(groups)
    require(groups and set(groups) <= set(GROUPS), 'invalid groups')
    results = validate_items(root, items, groups, breadth_parts)
    return write_export(root, items, results, workspace, groups, breadth_parts, campaign_policies)


def default_campaign_policies(worklist):
    path = Path(worklist).resolve().parent / 'campaign_policies.json'
    return path if path.is_file() else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='evaluation working directory')
    parser.add_argument('--worklist', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True, help='analysis workspace to write')
    parser.add_argument('--groups', nargs='+', choices=GROUPS, default=list(GROUPS))
    parser.add_argument('--breadth-parts', nargs='+', help='export only these BREADTH parts; selected core groups stay whole')
    parser.add_argument('--campaign-policies', type=Path,
                        help='campaign policy-order table (default: campaign_policies.json beside the work list)')
    args = parser.parse_args(argv)
    try:
        table_path = args.campaign_policies or default_campaign_policies(args.worklist)
        table = load_campaign_policies(table_path) if table_path else None
        manifest = export(args.root, read_jsonl(args.worklist), args.workspace, args.groups,
                          args.breadth_parts, table)
        print(json.dumps({'workspace': str(args.workspace), 'groups': manifest['groups'],
                          'evaluations': len(manifest['evaluations']), 'episodes': manifest['episodes']}, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print('PIN EXPORT FAILED: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
