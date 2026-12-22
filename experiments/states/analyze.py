#!/usr/bin/env python3
"""Export the validated evaluations of the state and adaptation studies and compute every estimate.

    analyze.py --root WORK_ROOT --worklist worklist.jsonl --out OUT_DIR

The evaluation working directory (--root) holds the outputs of run_pin_cert.sh. The driver
exports them into OUT_DIR/export (revalidating every evaluation), checks that each analysis
script's parser reads every evaluation exactly once, then runs the analysis scripts of this
repository with explicit arguments, in this order:

  reference masks     analysis/build_reference_masks.py: the reference-selected conditions
                      of tasks 0, 5 and 8 (VLA-JEPA three-seed mean success at least 0.75)
  certification       analysis/make_multitask_certification_table.py: standard score,
                      reference-selected success and gap per model and task, all ten tasks
  mask cross-check    the two derivations of the reference-selected set must agree
  X-VLA merge         analysis/merge_xvla_support.py -> certification_with_xvla.json
  thresholds          analysis/make_multitask_sensitivity.py (50%, 75%, 90%)
  suite inversion     analysis/make_suite_level_inversion.py
  family, 4 models    analysis/make_inversion_familywise.py
  family, states      analysis/make_state_cluster_inversion.py and ..._xvla.py
  h=10 panel          analysis/build_horizon_support.py -> horizon_support.json
  gap change          analysis/build_gap_change_intervals.py -> gap_change_intervals.json
  h=5 pi0.5           analysis/build_h5_pi05.py -> horizon_support_h5_pi05.json
  adaptation          ../adaptation/analysis/aggregate_o1.py -> adaptation/o1.json
  fixed statistics    ../adaptation/normalization/analyze_basestats_ft.py (h=5, then h=10)
  zero update         ../adaptation/normalization/analyze_zero_update.py

A step whose inputs are not completely exported is skipped with a printed reason. Every
command, its exit code and the hashes of its outputs go to OUT_DIR/analysis_manifest.json.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE / 'analysis'
ADAPTATION = HERE.parent / 'adaptation'
EXPORT = HERE / 'export'
sys.path.insert(0, str(EXPORT))
sys.path.insert(0, str(HERE / 'scratch'))

CELLS = ((0., 0.), (.04, 0.), (.08, 0.), (.12, 0.), (-.08, 0.), (0., -.08))
ADAPTATION_PARTS = ('adaptation_core', 'adaptation_n200_updates_frozen', 'adaptation_first50_updates_full',
                    'adaptation_rand50_updates_full', 'adaptation_rand50_updates_frozen',
                    'adaptation_rand50_epoch_full', 'adaptation_rand50_epoch_frozen')
STATE_DATE = '2026-09-06'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def complete(manifest, *parts):
    """Whether every named part (or group, for C2) is completely exported."""
    status = []
    for name in parts:
        entry = manifest.get('groups', {}).get(name) if name in ('C2', 'C3', 'C4', 'BREADTH') else manifest.get('parts', {}).get(name)
        status.append(bool(entry and entry.get('complete')))
    return all(status)


def mask_crosscheck(cert_path, mask_path, episodes_csv, out_path):
    """Cross-check the reference-selected set: the certification table's floating-point rule,
    the mask builder's integer rule, and a direct count from the reference episodes agree."""
    cert = json.loads(Path(cert_path).read_text())
    mask = json.loads(Path(mask_path).read_text())
    declared = Path(mask_path).with_suffix('.sha256').read_text().split()[0]
    if digest(mask_path) != declared:
        raise ValueError('reference mask detached SHA256 mismatch')
    counts = defaultdict(dict)
    with Path(episodes_csv).open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row['policy'] not in ('vjepa', 'vlajepa_official_ckpt', 'VLA-JEPA'):
                continue
            task, seed, episode = int(row['task']), int(row['seed']), int(row['episode'])
            key = task, seed, round(float(row['dx']), 8), round(float(row['dy']), 8)
            if episode in counts[key]:
                raise ValueError('duplicate reference episode: %r / %s' % (key, episode))
            if 'bank_state' not in row or int(row['bank_state']) != episode:
                raise ValueError('pinned reference episode lacks exact bank_state identity')
            if row['success'] not in ('0', '1', '0.0', '1.0'):
                raise ValueError('reference outcome is not binary')
            counts[key][episode] = int(float(row['success']))
    proof = {'rule': 'successes >= 45 of 60 (3 seeds x 20 bank states)', 'tasks': {}, 'empty_tasks': []}
    for task in range(10):
        decisions = cert['tasks'][str(task)]['variants']['vlajepa_witness']['mask']['cell_decisions']
        by_cell = {(round(float(c['dx']), 8), round(float(c['dy']), 8)): bool(c['certified']) for c in decisions}
        entries = []
        for cell in CELLS:
            successes = 0
            for seed in range(3):
                key = task, seed, *cell
                if set(counts[key]) != set(range(20)):
                    raise ValueError('reference coverage must be 20 bank states: %r' % (key,))
                successes += sum(counts[key].values())
            selected = cell != (0., 0.) and successes >= 45
            if cell != (0., 0.) and by_cell.get(cell) != selected:
                raise ValueError('certification threshold disagrees with integer mask: %r' % ((task, cell),))
            if str(task) in mask['tasks']:
                matching = [v for v in mask['tasks'][str(task)]['cells'].values()
                            if (float(v['dx']), float(v['dy'])) == cell]
                if len(matching) != 1 or matching[0]['successes'] != successes or matching[0]['trials'] != 60 or matching[0]['in_mask'] != selected:
                    raise ValueError('mask builder disagrees with reference episodes: %r' % ((task, cell),))
            entries.append({'dx': cell[0], 'dy': cell[1], 'successes': successes, 'trials': 60, 'selected': selected})
        size = sum(c['selected'] for c in entries)
        proof['tasks'][str(task)] = {'cells': entries, 'mask_size': size,
                                     'selected_episode_denominator_per_policy': size * 60}
        if not size:
            proof['empty_tasks'].append(task)
    proof['mask_sha256'] = declared
    proof['selected_total'] = sum(t['mask_size'] for t in proof['tasks'].values())
    dump(out_path, proof)
    return proof


class Driver:
    def __init__(self, workspace, out, python=sys.executable, replicates=None):
        self.workspace = Path(workspace).resolve()
        self.out = Path(out).resolve()
        self.source = self.workspace / 'source'
        self.results = self.source / 'results'
        self.python = str(python)
        self.replicates = replicates
        self.logs = self.out / 'logs'
        self.records = []
        self.mask_sizes = None

    # ---- paths of the estimates ----
    @property
    def mask(self):
        return self.results / 'REFERENCE_MASKS.v1.json'

    @property
    def state(self):
        return self.out / 'state'

    @property
    def cert(self):
        return self.state / 'multitask_certification.json'

    @property
    def cert_xvla(self):
        return self.out / 'certification_with_xvla.json'

    def boot(self, flag='--bootstrap-replicates'):
        return [] if self.replicates is None else [flag, str(self.replicates)]

    def plan(self, manifest):
        """The ordered steps, each with the reason it would be skipped, if any."""
        m = manifest
        R, S, O, mask = self.results, self.state, self.out, self.mask
        an = lambda name: str(ANALYSIS / name)
        ad = lambda sub, name: str(ADAPTATION / sub / name)
        norm = O / 'normalization'
        c2 = complete(m, 'C2')
        h10 = c2 and complete(m, 'state_h10')
        h5 = c2 and complete(m, 'state_h5_pi05')
        adaptation = c2 and complete(m, *ADAPTATION_PARTS)
        normalization = c2 and complete(m, 'normalization', 'legacy_normalization', 'adaptation_core')
        zero = c2 and normalization and complete(m, 'zero_update')
        c2_reason = None if c2 else 'group C2 (state study at the default horizon) is not completely exported'
        steps = [
            dict(name='reference_masks', ok=c2, reason=c2_reason,
                 argv=[an('build_reference_masks.py'), '--results-dir', str(R), '--out', str(mask)],
                 outputs=[mask, mask.with_suffix('.sha256')],
                 publish={mask: O / 'reference_masks' / mask.name,
                          mask.with_suffix('.sha256'): O / 'reference_masks' / mask.with_suffix('.sha256').name}),
            dict(name='certification', ok=c2, reason=c2_reason,
                 argv=[an('make_multitask_certification_table.py'), '--results-dir', str(R), '--output-dir', str(S)],
                 outputs=[self.cert]),
            dict(name='mask_crosscheck', ok=c2, reason=c2_reason, function=self.crosscheck,
                 outputs=[O / 'reference_masks' / 'pinned_mask_crosscheck.json']),
            dict(name='xvla_merge', ok=c2, reason=c2_reason,
                 argv=[an('merge_xvla_support.py'), '--certification', str(self.cert),
                       '--rows', str(R / 'xvla_support_rows.txt'), '--out', str(self.cert_xvla)],
                 outputs=[self.cert_xvla]),
            dict(name='threshold_sensitivity', ok=c2, reason=c2_reason,
                 argv=[an('make_multitask_sensitivity.py'), '--results-dir', str(R), '--output-dir', str(S)],
                 outputs=[S / 'tau_sensitivity.json', S / 'field_contrast_intervals.json']),
            dict(name='suite_inversion', ok=c2, reason=c2_reason, needs_masks=True,
                 argv=[an('make_suite_level_inversion.py'), '--results-dir', str(R), '--output-dir', str(S),
                       '--bootstrap-replicates', str(self.replicates if self.replicates is not None else 20000)],
                 outputs=[S / 'suite_level_inversion.json']),
            dict(name='family_four_models', ok=c2, reason=c2_reason, needs_masks=True,
                 argv=[an('make_inversion_familywise.py'), '--results-dir', str(R), '--output-dir', str(S)] + self.boot(),
                 outputs=[S / 'inversion_multiplicity.json']),
            dict(name='family_state_clusters', ok=c2, reason=c2_reason, needs_masks=True,
                 argv=[an('make_state_cluster_inversion.py'), '--results-dir', str(R), '--output-dir', str(S),
                       '--episodes', str(R / ('certification_episodes_%s.csv' % STATE_DATE)),
                       '--before-familywise', str(S / 'inversion_multiplicity.json'),
                       '--before-contrasts', str(S / 'field_contrast_intervals.json')] + self.boot(),
                 outputs=[S / ('inversion_multiplicity_%s.json' % STATE_DATE),
                          S / ('field_contrast_intervals_%s.json' % STATE_DATE)]),
            dict(name='family_state_clusters_xvla', ok=c2, reason=c2_reason, needs_masks=True,
                 argv=[an('make_state_cluster_inversion_xvla.py'), '--results-dir', str(R), '--output-dir', str(S),
                       '--registered', str(S / ('inversion_multiplicity_%s.json' % STATE_DATE))] + self.boot(),
                 outputs=[S / ('inversion_multiplicity_%s_xvla.json' % STATE_DATE)]),
            dict(name='horizon_support', ok=h10,
                 reason=c2_reason or 'part state_h10 (h=10 panel, C3 and BREADTH) is not completely exported',
                 argv=[an('build_horizon_support.py'), '--rows', str(R / 'horizon10_rows.txt'),
                       '--certification', str(self.cert_xvla), '--out-json', str(O / 'horizon_support.json'),
                       '--out-tex-dir', str(O / 'tables')],
                 outputs=[O / 'horizon_support.json']),
            dict(name='gap_change_intervals', ok=h10,
                 reason=c2_reason or 'part state_h10 (h=10 panel, C3 and BREADTH) is not completely exported',
                 argv=[an('build_gap_change_intervals.py'), '--episodes', str(self.workspace / 'pinned_episodes.jsonl.gz'),
                       '--horizon-support', str(O / 'horizon_support.json'),
                       '--out-json', str(O / 'gap_change_intervals.json'),
                       '--out-tex', str(O / 'tables' / 'gap_change_numbers.tex')],
                 outputs=[O / 'gap_change_intervals.json']),
            dict(name='h5_pi05', ok=h5, reason=c2_reason or 'part state_h5_pi05 is not completely exported',
                 argv=[an('build_h5_pi05.py'), '--rows', str(R / 'horizon5_pi05_rows.txt'),
                       '--certification', str(self.cert_xvla), '--out', str(O / 'horizon_support_h5_pi05.json')],
                 outputs=[O / 'horizon_support_h5_pi05.json']),
            dict(name='adaptation_contrasts', ok=adaptation,
                 reason=c2_reason or 'the adaptation parts (core and the six other regimes) are not completely exported',
                 argv=[ad('analysis', 'aggregate_o1.py'), '--episodes-csv', str(self.source / 'results_agg' / 'harvest.csv'),
                       '--out-prefix', str(O / 'adaptation' / 'o1'), '--reference-masks', str(mask),
                       '--results-root', str(self.source)] + self.boot('--replicates'),
                 outputs=[O / 'adaptation' / 'o1.json']),
        ]
        norm_reason = c2_reason or 'parts normalization, legacy_normalization and adaptation_core are not completely exported'
        for horizon in (5, 10):
            stem = norm / ('basestats_ft_h%d' % horizon)
            steps.append(dict(name='fixed_statistics_h%d' % horizon, ok=normalization, reason=norm_reason, mask_sizes=True,
                 argv=[ad('normalization', 'analyze_basestats_ft.py'), '--root', str(self.source), '--horizons', str(horizon),
                       '--out-json', str(stem.with_suffix('.json')), '--out-md', str(stem.with_suffix('.md'))] + self.boot('--replicates'),
                 outputs=[stem.with_suffix('.json')]))
        stem = norm / 'zero_update_h5'
        steps.append(dict(name='zero_update', ok=zero, reason=norm_reason if not normalization else
                          (c2_reason or 'part zero_update is not completely exported'), mask_sizes=True,
             argv=[ad('normalization', 'analyze_zero_update.py'), '--root', str(self.source),
                   '--trained-json', str(norm / 'basestats_ft_h5.json'),
                   '--out-json', str(stem.with_suffix('.json')), '--out-md', str(stem.with_suffix('.md'))] + self.boot('--replicates'),
             outputs=[stem.with_suffix('.json')]))
        return steps

    def crosscheck(self):
        proof = mask_crosscheck(self.cert, self.mask, self.results / ('certification_episodes_%s.csv' % STATE_DATE),
                                self.out / 'reference_masks' / 'pinned_mask_crosscheck.json')
        self.mask_sizes = {t: proof['tasks'][t]['mask_size'] for t in ('0', '5', '8')}
        print('reference-selected conditions: %d of 50; tasks 0/5/8 keep %s cells' % (
            proof['selected_total'], [self.mask_sizes[t] for t in ('0', '5', '8')]), flush=True)
        return proof

    def run_step(self, step):
        record = {'name': step['name']}
        if not step['ok']:
            record.update(status='skipped', reason=step['reason'])
            print('SKIP %s: %s' % (step['name'], step['reason']), flush=True)
            return record
        if step.get('needs_masks') and self.empty_tasks:
            record.update(status='skipped', reason='the reference selects no condition on tasks %s' % self.empty_tasks)
            print('SKIP %s: %s' % (step['name'], record['reason']), flush=True)
            return record
        for path in step.get('outputs', []):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        if 'function' in step:
            try:
                step['function']()
            except (ValueError, OSError, KeyError, TypeError) as exc:
                record.update(status='failed', reason=str(exc))
                print('FAILED %s: %s' % (step['name'], exc), flush=True)
                return record
            record.update(status='done', outputs={str(p): digest(p) for p in step['outputs'] if Path(p).is_file()})
            return record
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        if step.get('mask_sizes'):
            if not self.mask_sizes:
                raise ValueError('the mask cross-check must run before the normalization analyses')
            env['PINNED_MASK_SIZES'] = json.dumps(self.mask_sizes)
        command = [self.python] + step['argv']
        self.logs.mkdir(parents=True, exist_ok=True)
        log = self.logs / ('%02d_%s.log' % (len(self.records), step['name']))
        print('RUN %s: %s' % (step['name'], ' '.join(command[1:])), flush=True)
        with log.open('w') as handle:
            result = subprocess.run(command, cwd=str(self.source), env=env, stdout=handle, stderr=subprocess.STDOUT)
        record.update(argv=command, exit=result.returncode, log=str(log),
                      env={'PINNED_MASK_SIZES': env['PINNED_MASK_SIZES']} if step.get('mask_sizes') else {})
        if result.returncode:
            record['status'] = 'failed'
            print('FAILED %s (exit %d): see %s\n%s' % (step['name'], result.returncode, log,
                                                       log.read_text()[-1500:]), flush=True)
            return record
        missing = [str(p) for p in step['outputs'] if not Path(p).is_file()]
        if missing:
            record.update(status='failed', reason='outputs not written: %s' % missing)
            print('FAILED %s: outputs not written %s' % (step['name'], missing), flush=True)
            return record
        for source_path, target in step.get('publish', {}).items():
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, target)
        record.update(status='done', outputs={str(p): digest(p) for p in step['outputs']})
        return record

    def run(self, manifest, dry_run=False):
        self.empty_tasks = []
        steps = self.plan(manifest)
        if dry_run:
            for step in steps:
                if step['ok']:
                    print('PLAN %s: %s' % (step['name'], ' '.join(step.get('argv', ['(in-process cross-check)']))))
                else:
                    print('SKIP %s: %s' % (step['name'], step['reason']))
            return steps
        for step in steps:
            record = self.run_step(step)
            self.records.append(record)
            if step['name'] == 'mask_crosscheck' and record['status'] == 'done':
                proof = json.loads((self.out / 'reference_masks' / 'pinned_mask_crosscheck.json').read_text())
                self.empty_tasks = proof['empty_tasks']
            if record['status'] == 'failed' and step['name'] in ('reference_masks', 'certification', 'mask_crosscheck', 'xvla_merge'):
                # Every later estimate reads these; there is nothing to compute without them.
                for later in steps[steps.index(step) + 1:]:
                    self.records.append({'name': later['name'], 'status': 'skipped',
                                         'reason': 'prerequisite %s failed' % step['name']})
                break
        dump(self.out / 'analysis_manifest.json', {
            'workspace': str(self.workspace), 'export_manifest_sha256': digest(self.workspace / 'export_manifest.json'),
            'replicates_override': self.replicates, 'steps': self.records})
        return self.records


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, help='evaluation working directory (the outputs of run_pin_cert.sh)')
    ap.add_argument('--worklist', type=Path, help='the work list that was run (JSONL)')
    ap.add_argument('--out', type=Path, required=True, help='directory that receives the estimates')
    ap.add_argument('--workspace', type=Path, help='export workspace (default: OUT/export)')
    ap.add_argument('--groups', nargs='+', default=['C2', 'C3', 'C4', 'BREADTH'], help='groups to export')
    ap.add_argument('--campaign-policies', type=Path,
                    help='campaign policy-order table (default: campaign_policies.json beside the work list)')
    ap.add_argument('--skip-export', action='store_true', help='reuse an existing export workspace')
    ap.add_argument('--skip-gate', action='store_true', help='do not rerun the parser check')
    ap.add_argument('--replicates', type=int, help='bootstrap replicates for a quick inspection run (not the paper values)')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--dry-run', action='store_true', help='print the planned commands and run nothing')
    args = ap.parse_args(argv)
    workspace = args.workspace or args.out / 'export'
    if not args.skip_export and not args.dry_run:
        if args.root is None or args.worklist is None:
            ap.error('--root and --worklist are required unless --skip-export is given')
        import pin_export
        from pin_cert_common import read_jsonl
        table_path = args.campaign_policies or pin_export.default_campaign_policies(args.worklist)
        table = pin_export.load_campaign_policies(table_path) if table_path else None
        manifest = pin_export.export(args.root, read_jsonl(args.worklist), workspace, args.groups, None, table)
        print('exported %d evaluations (%d episodes) to %s' % (len(manifest['evaluations']), manifest['episodes'], workspace), flush=True)
    manifest_path = workspace / 'export_manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    elif args.dry_run:
        manifest = {'groups': {g: {'complete': True} for g in ('C2', 'C3', 'C4', 'BREADTH')},
                    'parts': {p: {'complete': True} for p in ADAPTATION_PARTS + (
                        'state_default', 'state_h10', 'state_h5_pi05', 'normalization', 'legacy_normalization', 'zero_update')}}
    else:
        ap.error('no export manifest in %s; run without --skip-export' % workspace)
    if not args.skip_gate and not args.dry_run:
        import pin_parser_gate
        report = pin_parser_gate.gate(workspace)
        (workspace / 'parser_gate.json').write_text(json.dumps(report, indent=2) + '\n')
        print('parser check passed: %d evaluations, %d episodes' % (report['evaluations'], report['episodes']), flush=True)
    driver = Driver(workspace, args.out, args.python, args.replicates)
    records = driver.run(manifest, dry_run=args.dry_run)
    if args.dry_run:
        return 0
    failed = [r['name'] for r in records if r['status'] == 'failed']
    print('done: %d steps, %d skipped, %d failed' % (
        len(records), sum(r['status'] == 'skipped' for r in records), len(failed)), flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
