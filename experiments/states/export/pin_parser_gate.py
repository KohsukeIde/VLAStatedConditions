#!/usr/bin/env python3
"""Run the analysis scripts' own parsers on an export and prove exact evaluation coverage.

Every analysis script that reads the workspace must read each exported evaluation exactly
once, with the same success rate and the same ordered episode outcomes the validator
accepted. The scripts are imported from their directories in this repository.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import gzip
import importlib
import json
from pathlib import Path
import sys
import tempfile

from pin_export import DISPLAY, H10_ROWS, H5_ROWS, STATE_FILES, XVLA_ROWS, canonical_label, json_bytes, require, sha256

HERE = Path(__file__).resolve().parent
ANALYSIS_DIRS = (HERE.parent / 'analysis',
                 HERE.parents[1] / 'adaptation' / 'analysis',
                 HERE.parents[1] / 'adaptation' / 'normalization')


@contextmanager
def consumer_modules(directories=ANALYSIS_DIRS):
    """Import the analysis modules from this repository, then leave sys.modules as it was."""
    names = {p.stem for directory in directories for p in Path(directory).glob('*.py')}
    saved = {name: sys.modules[name] for name in names if name in sys.modules}
    previous_path = list(sys.path)
    for name in names:
        sys.modules.pop(name, None)
    for directory in reversed(directories):
        sys.path.insert(0, str(directory))
    try:
        yield
    finally:
        sys.path[:] = previous_path
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def cell(dx, dy):
    return round(float(dx), 10), round(float(dy), 10)


def state_key(item):
    return item['task'], DISPLAY[item['policy']], item['seed'], cell(item['dx'], item['dy'])


def block_key(item):
    return item['tag'], item['fs_name'], item['seed'], item['dx'], item['dy']


def exact_rows(name, actual, expected, key=state_key):
    """Rows are a sequence: duplicates cannot be hidden by a parser's dict."""
    wanted = {key(i): i for i in expected}
    require(len(wanted) == len(expected), name + ': duplicate expected evaluation identity')
    counts = Counter(k for k, _ in actual)
    missing = [str(k) for k in wanted if counts[k] != 1]
    extra = [str(k) for k in counts if k not in wanted or counts[k] != 1]
    require(not missing and not extra, '%s: each validated eval must be read exactly once; missing/duplicate=%s extra=%s' %
            (name, missing[:8], extra[:8]))
    for k, value in actual:
        require(abs(float(value) - wanted[k]['success']) <= 1e-12,
                '%s: rate changed for %s: %s != %s' % (name, k, value, wanted[k]['success']))
    return {'consumer': name, 'evaluations': len(actual), 'expected': len(expected), 'passed': True}


def exact_episode_csv(path, expected, key_function, label_function):
    wanted = {key_function(i): i for i in expected}
    require(len(wanted) == len(expected), 'duplicate episode block identity')
    found = defaultdict(list)
    with Path(path).open(newline='') as handle:
        for row in csv.DictReader(handle):
            k = label_function(row)
            require(k in wanted, '%s: unexpected episode block %s' % (path.name, k))
            episode = int(row['episode'])
            require(int(row.get('bank_state', episode)) == episode,
                    '%s: episode does not equal bank-state id' % path.name)
            if 'work_item_id' in row:
                require(row['work_item_id'] == wanted[k]['id'], 'episode work-item id changed')
            require(row.get('block_len', '20') == '20', 'episode block_len changed')
            require(row['success'] in ('0', '1'), 'nonbinary episode success')
            found[k].append((episode, int(row['success'])))
    require(set(found) == set(wanted), '%s: missing episode blocks' % path.name)
    for k, observations in found.items():
        require(sorted(e for e, _ in observations) == list(range(20)),
                '%s: each bank-state id must occur once in block %s' % (path.name, k))
        require([v for _, v in sorted(observations)] == wanted[k]['ordered_successes'],
                '%s: ordered pinned outcomes changed for %s' % (path.name, k))
    return {'consumer': path.name, 'evaluations': len(found), 'episodes': sum(map(len, found.values())), 'passed': True}


def prefixed_rows(name, path, pattern, names, expected):
    """Task-prefixed row files (h=10, h=5): every line is one exported evaluation."""
    actual = []
    for line in Path(path).read_text().splitlines():
        m = pattern.search(line)
        require(m is not None, name + ': parser skipped an exported row')
        t, p, s, dx, dy, val = m.groups()
        actual.append(((int(t), names.get(p, p), int(s), cell(dx, dy)), float(val)))
    return exact_rows(name, actual, expected)


def gate(workspace):
    workspace = Path(workspace).resolve()
    manifest_path = workspace / 'export_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get('schema') == 'pinned.compatibility.v1' and manifest.get('mode') == 'pinned',
            'parser gate requires a validated pinned export manifest')
    evaluations = manifest['evaluations']
    require(evaluations and len({i['id'] for i in evaluations}) == len(evaluations),
            'empty or duplicate evaluation index')
    ids = {i['id'] for i in evaluations}
    for relative, entry in manifest['files'].items():
        path = workspace / relative
        require(workspace in path.resolve().parents, 'export path escapes workspace')
        require(sha256(path) == entry['sha256'], 'export file hash changed: ' + relative)
        require(set(entry['eval_ids']) <= ids, 'file index names unvalidated evaluation')
        require(len(entry['eval_ids']) == len(set(entry['eval_ids'])), 'file index duplicates evaluation')
    source, results_dir = workspace / 'source', workspace / 'source/results'
    checks = []
    with consumer_modules():
        cd = importlib.import_module('certification_data')
        mt = importlib.import_module('make_multitask_certification_table')
        o1 = importlib.import_module('aggregate_o1')
        norm = importlib.import_module('analyze_basestats_ft')
        mask = importlib.import_module('build_reference_masks')
        merge = importlib.import_module('merge_xvla_support')
        horizon_module = importlib.import_module('build_horizon_support')
        h5_module = importlib.import_module('build_h5_pi05')
        state = [i for i in evaluations if i['group'] == 'C2' and i['policy'] != 'xvla']
        xvla = [i for i in evaluations if i['group'] == 'C2' and i['policy'] == 'xvla']
        horizon = [i for i in evaluations if i['part'] == 'state_h10']
        h5 = [i for i in evaluations if i['part'] == 'state_h5_pi05']

        parsed0 = cd.parse_result_files([results_dir / n for n in STATE_FILES])
        require(not parsed0.rejected, 'certification parser rejected exported rows')
        actual = [((0, r.policy, r.seed, r.cell), r.success) for r in parsed0.accepted]
        for task in range(1, 10):
            parsed = mt.parse_multitask_file(results_dir / ('mt5_t%d_results.txt' % task), task)
            require(not parsed.rejected, 'multitask parser rejected exported rows')
            actual.extend(((r.task, r.policy, r.seed, r.cell), r.success) for r in parsed.accepted)
        checks.append(exact_rows('certification_data + parse_multitask_file', actual, state))

        xvla_path = results_dir / XVLA_ROWS
        # The loader keeps the first duplicate. Require the raw regex receipt count
        # as well as its returned keys, so a repeated receipt is a hard failure.
        raw_x = []
        for line in xvla_path.read_text().splitlines():
            m = merge.ROW.search(line)
            require(m is not None and 'xvla' in m[2], 'merge parser skipped an exported X-VLA row')
            raw_x.append(((int(m[1]), 'X-VLA', int(m[3]), cell(m[4], m[5])), float(m[6])))
        checks.append(exact_rows('merge_xvla_support.ROW', raw_x, xvla))
        loaded_x = merge.load_rows(xvla_path)
        checks.append(exact_rows('merge_xvla_support.load_rows',
            [((t, 'X-VLA', s, c), value) for (t, s, c), value in loaded_x.items()], xvla))

        checks.append(prefixed_rows('build_horizon_support.ROW + NAME', results_dir / H10_ROWS,
                                    horizon_module.ROW, horizon_module.NAME, horizon))
        if h5:
            checks.append(prefixed_rows('build_h5_pi05.ROW', results_dir / H5_ROWS,
                                        h5_module.ROW, horizon_module.NAME, h5))

        harvest_path = source / 'results_agg/harvest.csv'
        loaded = o1.load(harvest_path)
        actual_harvest = []
        for (campaign, policy), seeds in loaded.items():
            for seed, cells in seeds.items():
                for (dx, dy), outcomes in cells.items():
                    require(len(outcomes) == 20, 'O1 loader accepted incomplete episode block')
                    actual_harvest.append(((campaign, policy, seed, dx, dy), float(outcomes.mean())))
        checks.append(exact_rows('aggregate_o1.load (phase1_stats.load_blocks)', actual_harvest,
                                 evaluations, block_key))
        checks.append(exact_episode_csv(harvest_path, evaluations, block_key,
            lambda r: (r['campaign'], r['policy'], int(r['seed']), r['dx'], r['dy'])))

        campaigns = defaultdict(list)
        for i in evaluations:
            campaigns[i['tag']].append(i)
        rows = []
        for tag, campaign_items in campaigns.items():
            wanted = {i['fs_name'] for i in campaign_items}
            directories, receipts, _ = norm.inventory(source, {tag: wanted})
            require(set(directories) == {block_key(i) for i in campaign_items},
                    'normalization inventory dropped/added eval directories: ' + tag)
            require(all(len(paths) == 1 for paths in directories.values()),
                    'normalization inventory found duplicate eval directories: ' + tag)
            for key, values in receipts.items():
                for receipt in values:
                    require(receipt['exit'] == 0, 'consumer read nonzero accepted process exit')
                    rows.append((key, receipt['success']))
            for item in campaign_items:
                info = json.loads((workspace / item['canonical_eval_info']).read_text())
                metrics = info['per_task'][0]['metrics']
                require(metrics['sum_rewards'] == item['ordered_successes'] and
                        metrics['successes'] == [bool(v) for v in item['ordered_successes']],
                        'canonical eval_info disagrees with accepted pinned episode order')
        checks.append(exact_rows('analyze_basestats_ft.inventory/read_rows (also zero-update)', rows,
                                 evaluations, block_key))
        zero_specs = []
        for task in (0, 5, 8):
            tags = {name: '%s_t%d_h5' % (prefix, task)
                    for name, prefix in (('field_tag', 'zu'), ('bench_tag', 'zubench'))
                    if '%s_t%d_h5' % (prefix, task) in campaigns}
            if tags:
                zero_specs.append({'task': task, 'horizon': 5, 'tags': tags})
        if zero_specs:
            zero = importlib.import_module('analyze_zero_update')
            receipts = zero.campaign_manifests(source, zero_specs)
            checks.append({'consumer': 'analyze_zero_update.campaign_manifests',
                           'campaigns': len(receipts), 'passed': True})

        state_path = results_dir / 'certification_episodes_2026-09-06.csv'
        xep_path = results_dir / 'xvla_episodes.csv'
        sc = importlib.import_module('make_state_cluster_inversion')
        checks.append(exact_episode_csv(state_path, state, state_key,
            lambda r: (int(r['task']), sc._policy_display_name(int(r['task']), r['policy']),
                       int(r['seed']), cell(r['dx'], r['dy']))))
        checks.append(exact_episode_csv(xep_path, xvla, state_key,
            lambda r: (int(r['task']), 'X-VLA' if r['policy'] == 'ckpts/xvla' else r['policy'],
                       int(r['seed']), cell(r['dx'], r['dy']))))
        if len(state) == 900:
            sensitivity = importlib.import_module('make_multitask_sensitivity')
            source_data = sensitivity._load_sources([results_dir / n for n in STATE_FILES],
                mt.default_multitask_paths(results_dir))
            loaded_tensors = sc.load_episode_tensors(state_path, source_data)
            checks.append({'consumer': 'make_state_cluster_inversion.load_episode_tensors',
                           'evaluations': loaded_tensors['episode_rows'] // 20, 'passed': True})
            if len(xvla) == 180:
                extension = importlib.import_module('make_state_cluster_inversion_xvla')
                rates = extension.load_rate_matrices(xvla_path)
                extension.register_policy()
                source_data = extension.splice(source_data, rates, xvla_path)
                with tempfile.TemporaryDirectory(prefix='.pin-parser-', dir=str(workspace)) as temporary:
                    combined = extension.combined_episode_file(state_path, xep_path, Path(temporary) / 'combined.csv')
                    loaded_tensors = sc.load_episode_tensors(combined, source_data)
                checks.append({'consumer': 'X-VLA load_rate_matrices + combined_episode_file + load_episode_tensors',
                               'evaluations': loaded_tensors['episode_rows'] // 20, 'passed': True})

        references = [i for i in evaluations if i['group'] == 'C2' and i['policy'] == 'vlajepa']
        reference_path = results_dir / 'episodes_final_20260830.csv'
        reference_key = lambda i: ('mt5', 't%d_vlajepa_official_ckpt' % i['task'], i['seed'], i['dx'], i['dy'])
        checks.append(exact_episode_csv(reference_path, references, reference_key,
            lambda r: (r['campaign'], r['policy'], int(r['seed']), r['dx'], r['dy'])))
        for task in sorted({i['task'] for i in references}):
            counts = mask.episode_level_counts(reference_path, 'mt5', 't%d_vlajepa_official_ckpt' % task)
            expected_counts = {(str(i['seed']), i['dx'], i['dy']): (i['successes'], 20)
                               for i in references if i['task'] == task}
            require(counts == expected_counts, 'build_reference_masks episode parser disagrees')
        checks.append({'consumer': 'build_reference_masks.episode_level_counts',
                       'evaluations': len(references), 'passed': True})

    all_records = defaultdict(list)
    with gzip.open(workspace / 'pinned_episodes.jsonl.gz', 'rt') as handle:
        for line in handle:
            record = json.loads(line)
            require(record['work_item_id'] in ids, 'gz episode has unknown work-item id')
            require(record['raw_exit'] == 0, 'gz episode has nonzero accepted process exit')
            all_records[record['work_item_id']].append(record)
    require(set(all_records) == ids, 'gz episodes missing validated eval')
    for i in evaluations:
        records = all_records[i['id']]
        require([r['bank_state'] for r in records] == list(range(20)), 'gz bank-state identities changed')
        require([int(r['success']) for r in records] == i['ordered_successes'], 'gz outcomes changed')
    return {'schema': 'pinned.parser_gate.v1', 'passed': True,
            'export_manifest_sha256': sha256(manifest_path), 'evaluations': len(evaluations),
            'episodes': sum(len(rows) for rows in all_records.values()), 'checks': checks}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.workspace / 'parser_gate.json'
    try:
        report = gate(args.workspace)
        out.write_bytes(json_bytes(report))
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        report = {'schema': 'pinned.parser_gate.v1', 'passed': False, 'error': str(exc)}
        if args.workspace.exists():
            out.write_bytes(json_bytes(report))
        print('PIN PARSER GATE FAILED: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
