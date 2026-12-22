#!/usr/bin/env python3
"""Verify saved summaries by running released analyses on episode exports."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(sys.argv[1])


def load(name):
    with gzip.open(ROOT / 'data/pinned' / name, 'rt') as stream:
        return [json.loads(line) for line in stream]


def read_json(name):
    return json.loads((ROOT / name).read_text())


def compare(name, pairs, digits):
    """Compare at the stored precision; report unrounded absolute differences."""
    differences = []
    for key, actual, expected in pairs:
        differences.append(abs(actual - expected))
        if round(actual, digits) != round(expected, digits):
            raise ValueError('%s %s: episodes=%r summary=%r' % (name, key, actual, expected))
    assert differences, name
    print('PASS %s: %d cells, maximum absolute difference %.12g (stored precision %d)' %
          (name, len(differences), max(differences), digits))


def standard_groups(names, key):
    groups = defaultdict(dict)
    for name in names:
        for row in load(name):
            cell = key(row)
            if cell is None:
                continue
            unit = (row['task'], row['state'])
            assert row['success'] in (0, 1)
            assert unit not in groups[cell], ('duplicate', cell, unit)
            groups[cell][unit] = row['success']
    expected = {(t, s) for t in range(10) for s in range(50)}
    assert all(set(v) == expected for v in groups.values()), 'incomplete standard cell'
    return groups


def check_standard():
    groups = standard_groups(['B2_episodes.jsonl.gz'],
                             lambda r: (r['policy'] + '_h%d' % r['horizon'], r['suite']))
    rows = read_json('data/pinned/B2_aggregate_e0_format.json')
    assert len(rows) == len(groups) == 48
    pairs = []
    for row in rows:
        key = (row['policy'], row['suite'])
        values = groups.pop(key)
        assert row['n'] == len(values) and row['successes'] == sum(values.values())
        pairs.append((key, 100 * sum(values.values()) / len(values), row['success_pct']))
    compare('B2_aggregate_e0_format.json', pairs, 1)
    groups = standard_groups(['B3_episodes.jsonl.gz'],
                             lambda r: (r['policy'], r['suite'], r['suffix_words']))
    rows = read_json('data/pinned/B3_aggregate_suffix_format.json')
    assert len(rows) == len(groups) == 32
    assert {(r['policy'], r['suite'], r['suffix_words']) for r in rows} == set(groups)
    pairs = []
    for row in rows:
        rates = {}
        for arm, suffix in [('clean', 0), ('suffixed', row['suffix_words'])]:
            values = groups[row['policy'], row['suite'], suffix]
            assert row[arm]['n'] == len(values) and row[arm]['successes'] == sum(values.values())
            rates[arm] = 100 * sum(values.values()) / len(values)
            pairs.append(((row['policy'], suffix, arm), rates[arm], row[arm]['success_pct']))
        pairs.append(((row['policy'], row['suffix_words'], 'delta_pp'),
                      rates['suffixed'] - rates['clean'], row['delta_pp']))
    compare('B3_aggregate_suffix_format.json (64 rates + 32 deltas)', pairs, 1)
    groups = standard_groups(['C1_episodes.jsonl.gz', 'B4_episodes.jsonl.gz'],
                             lambda r: (r['policy'], r['suite']) if r['horizon'] is None else None)
    rows = [r for r in read_json('data/e0_calibration.json')
            if r['condition'] == 'released' and r['policy'] not in ('oft', 'oftplus')]
    assert len(rows) == len(groups) == 32
    pairs = []
    for row in rows:
        key = (row['policy'], row['suite'])
        values = groups.pop(key)
        assert row['n'] == len(values)
        pairs.append((key, 100 * sum(values.values()) / len(values), row['success_pct']))
    compare('e0_calibration.json default horizon', pairs, 1)
    print('EXCLUDED e0_calibration OpenVLA-OFT rows: produced by that model\'s own evaluation code')


def state_groups(rows, key):
    groups = defaultdict(dict)
    for row in rows:
        cell = key(row)
        unit = (row['seed'], row['bank_state'])
        assert row['success'] in (0, 1) and row['pin_exact']
        assert unit not in groups[cell], ('duplicate', cell, unit)
        groups[cell][unit] = row['success']
    return groups


def mean(values):
    return sum(values) / len(values)


def check_h5():
    groups = state_groups(load('h5_pi05_pinned_episodes.jsonl.gz'),
                          lambda r: (r['task'], float(r['dx']), float(r['dy'])))
    expected = {(s, i) for s in range(3) for i in range(20)}
    assert len(groups) == 60 and all(set(v) == expected for v in groups.values())
    cert = read_json('data/certification_with_xvla.json')
    summary = read_json('data/horizon_support_h5_pi05.json')['pi0.5']
    pairs, benches, fields = [], [], []
    for task in range(10):
        decisions = cert['tasks'][str(task)]['variants']['vlajepa_witness']['mask']['cell_decisions']
        mask = {(float(c['dx']), float(c['dy'])) for c in decisions if c.get('certified')}
        mask.discard((0., 0.))
        b = mean(list(groups[task, 0., 0.].values()))
        f = mean([mean(list(groups[(task,) + c].values())) for c in sorted(mask)])
        saved = summary[str(task)]
        assert saved['cells'] == len(mask) and saved['seeds'] == 3
        for k, v in [('bench', b), ('field', f), ('gap', b-f)]:
            pairs.append(((task, k), v, saved[k]))
        # The saved h=5 summary is consistent with averaging four-decimal task records.
        benches.append(round(b, 4)); fields.append(round(f, 4))
    assert summary['summary']['tasks'] == 10
    for k, v in [('bench5', mean(benches)), ('field5', mean(fields)),
                 ('gap5', mean(benches)-mean(fields))]:
        pairs.append((k, v, summary['summary'][k]))
    compare('horizon_support_h5_pi05.json (h=5 only)', pairs, 4)


def check_adaptation():
    import re
    snapshot = read_json('source_snapshots/o1_corrected.json')
    groups = defaultdict(dict)
    for row in load('C4_pinned_episodes.jsonl.gz') + load('BREADTH_adaptation_pinned_episodes.jsonl.gz'):
        if not row['part'].startswith('adaptation_'):
            continue
        task = row['task']
        if row['policy'] == 'pi05_libero_ckpt':
            slug, train, subset = 'base', 0, 0
        else:
            match = re.fullmatch(r'outputs/train/pi05_vla_curated_n200_task(\d+)_ts([123])'
                                 r'(_n50s(11|12|13)|_n50)?(_ep)?(_frz)?/checkpoints/last/pretrained_model',
                                 row['policy'])
            if not match:
                raise ValueError('unmatched adaptation checkpoint: ' + row['policy'])
            t, train, size, subset, epoch, frozen = match.groups()
            assert int(t) == task
            train, subset = int(train), int(subset or 0)
            slug = ('rand50' if subset else 'first50' if size else 'n200')
            slug += '_epoch' if epoch else '_updates'
            slug += '_frozen' if frozen else '_full'
        expected_part = 'adaptation_core' if slug in ('base', 'n200_updates_full') else 'adaptation_' + slug
        assert row['part'] == expected_part, (row['part'], slug)
        cell = (float(row['dx']), float(row['dy']))
        endpoint = 'bench' if cell == (0., 0.) else 'field'
        campaigns = snapshot['evaluation_plan_scope'][endpoint][str(task)][slug].split('+')
        assert row['campaign'] in ['pin_' + c for c in campaigns], (slug, row['campaign'])
        key = (task, slug, train, subset, cell)
        unit = (row['seed'], row['bank_state'])
        assert unit not in groups[key], ('duplicate adaptation unit', key, unit)
        assert row['pin_exact'] and row['success'] in (0, 1)
        groups[key][unit] = row['success']
    rates = {}
    for task, slug in {(k[0], k[1]) for k in groups}:
        policies = {(k[2], k[3]) for k in groups if k[:2] == (task, slug)}
        expected_policies = {(0, 0)} if slug == 'base' else {
            (t, s) for t in (1, 2, 3) for s in ((11, 12, 13) if slug.startswith('rand50') else (0,))}
        assert policies == expected_policies, (task, slug, policies)
        mask = {tuple(map(float, c)) for c in snapshot['reference_masks'][str(task)]}
        all_cells = {(0.04, 0.), (0.08, 0.), (0.12, 0.), (-0.08, 0.), (0., -0.08)}
        for train, subset in policies:
            assert {k[4] for k in groups if k[:4] == (task, slug, train, subset)} == all_cells | {(0., 0.)}
            for cell in all_cells | {(0., 0.)}:
                units = groups[task, slug, train, subset, cell]
                assert set(units) == {(s, i) for s in range(10 if cell == (0., 0.) else 3) for i in range(20)}
        for endpoint, cells in [('bench', {(0., 0.)}), ('field_ref', mask), ('field_stress', all_cells)]:
            rates[task, slug, endpoint] = mean([
                mean(list(groups[task, slug, t, s, c].values())) for t, s in sorted(policies) for c in sorted(cells)])
    for name in ['data/adaptation.json', 'source_snapshots/o1_corrected.json']:
        rows = read_json(name)['arms']
        assert len(rows) == 24 and {(r['task'], r['slug']) for r in rows} == {k[:2] for k in rates}
        pairs = []
        for row in rows:
            for endpoint in ['bench', 'field_ref', 'field_stress']:
                if endpoint not in row:
                    continue
                key = (row['task'], row['slug'], endpoint)
                value = rates[key]
                pairs.append((key, value, row[endpoint]))
                delta = 'delta_' + endpoint
                if delta in row:
                    pairs.append(((key, delta), value-rates[row['task'], 'base', endpoint], row[delta]))
        compare(name + ' (arm rates and deltas)', pairs, 6)


def main():
    check_standard()
    check_h5()
    check_adaptation()
    groups = defaultdict(dict)
    for row in load('RB_pairedrng_legacy_episodes.jsonl.gz'):
        assert row['success'] in (0, 1)
        assert row['seed'] == (101, 202, 303)[row['repetition'] - 1]
        key = (row['model'], row['horizon'], row['suite'], row['repetition'], row['condition'])
        assert row['instance'] not in groups[key], ('duplicate', key, row['instance'])
        groups[key][row['instance']] = row['success']
    suites = ('libero_object', 'libero_spatial', 'libero_goal', 'libero_10')
    expected = {(m, h, s, r, c) for m in ('pi0', 'pi05', 'smolvla', 'smolvla_plus')
                for h in (10, 50) for s in suites for r in (1, 2, 3) for c in ('shipped', 'repaired')}
    expected |= {(m, 50, s, r, 'padded') for m in ('smolvla', 'smolvla_plus')
                 for s in suites for r in (1, 2, 3)}
    assert set(groups) == expected, 'legacy cell inventory differs'
    with tempfile.TemporaryDirectory(prefix='episode-summary-') as directory:
        temp = Path(directory)
        for suite in suites:
            for name in ('pairedrng_ids_%s.json' % suite, 'eval_table_libero_plus_%s.csv' % suite):
                shutil.copyfile(ROOT / 'source_snapshots' / name, temp / name)
        for (model, horizon, suite, rep, condition), outcomes in groups.items():
            endpoint = model + ('_h10' if horizon == 10 else '') + '_r%d' % rep
            path = temp / 'eval/pairedrng' / suite / endpoint / condition / 'chunk_sel100/eval_info.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(per_task=[dict(task_id=i, metrics=dict(successes=[v]))
                                                     for i, v in outcomes.items()])))
        for script, report in [('pairedrng/pairedrng_analyze.py', 'pairedrng_analysis.md'),
                               ('padded/padded_analyze.py', 'padded_analysis.md')]:
            subprocess.run([sys.executable, str(REPO / 'experiments/liberoplus' / script),
                            '--results', str(temp)], check=True, stdout=subprocess.DEVNULL)
            # Headers/prose changed since the saved reports; compare every table cell and verdict.
            relevant = lambda text: [line for line in text.splitlines()
                                     if line.startswith('|') or line.startswith('- smolvla')]
            actual = relevant((temp / report).read_text())
            expected_lines = relevant((ROOT / 'source_snapshots' / report).read_text())
            if actual != expected_lines:
                import difflib
                raise ValueError(report + '\n' + '\n'.join(difflib.unified_diff(expected_lines, actual)))
            print('PASS ' + report + ': all table cells and numeric verdicts (%d lines)' % len(actual))
    groups = defaultdict(dict)
    keys = ('policy', 'bench', 'chunk', 'task', 'job')
    for row in load('RB_simplerenv_episodes.jsonl.gz'):
        key = tuple(row[k] for k in keys)
        assert row['episode'] not in groups[key] and row['success'] in (0, 1)
        groups[key][row['episode']] = row['success']
    summary = json.loads((ROOT / 'data/simplerenv_horizon.json').read_text())
    assert len(summary) == len(groups) == 42
    for row in summary:
        values = groups.pop(tuple(row[k] for k in keys))
        assert set(values) == set(range(24))
        assert row['n'] == len(values) and row['successes'] == sum(values.values()), row
        assert row['success'] == round(sum(values.values()) / len(values), 4), row
    assert not groups
    print('PASS simplerenv_horizon.json: 42 cells, 1008 episodes, all counts and rates')
    for name in ('random_words.json', 'pairedrng_all.json'):
        assert json.loads((ROOT / 'data' / name).read_text()) == json.loads(
            (ROOT / 'source_snapshots' / name).read_text()), name + ': parsed values differ'
        print('PASS ' + name + ': exact parsed equality to paper snapshot')


if __name__ == '__main__':
    main()
