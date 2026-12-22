"""The analysis driver's plan: order, explicit arguments, and skipping on incomplete exports."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'experiments' / 'states'))
import analyze

ALL_PARTS = analyze.ADAPTATION_PARTS + ('state_default', 'state_h10', 'state_h5_pi05',
                                        'normalization', 'legacy_normalization', 'zero_update')


def manifest(complete_parts=ALL_PARTS, complete_groups=('C2', 'C3', 'C4', 'BREADTH')):
    return {'groups': {g: {'complete': g in complete_groups} for g in ('C2', 'C3', 'C4', 'BREADTH')},
            'parts': {p: {'complete': p in complete_parts} for p in ALL_PARTS}}


def test_plan_order_and_wiring(tmp_path):
    driver = analyze.Driver(tmp_path / 'ws', tmp_path / 'out')
    steps = driver.plan(manifest())
    names = [s['name'] for s in steps]
    assert names == ['reference_masks', 'certification', 'mask_crosscheck', 'xvla_merge', 'threshold_sensitivity',
                     'suite_inversion', 'family_four_models', 'family_state_clusters', 'family_state_clusters_xvla',
                     'horizon_support', 'gap_change_intervals', 'h5_pi05', 'adaptation_contrasts',
                     'fixed_statistics_h5', 'fixed_statistics_h10', 'zero_update']
    assert all(s['ok'] for s in steps)
    by = {s['name']: s for s in steps}
    produced = set()
    for step in steps:
        for token in step.get('argv', []):
            if token.startswith(str(tmp_path / 'out')) and token in produced:
                continue
        produced.update(str(p) for p in step['outputs'])
    # later steps read what earlier steps wrote, by the same path
    assert str(by['xvla_merge']['outputs'][0]) in by['horizon_support']['argv']
    assert str(by['horizon_support']['outputs'][0]) in by['gap_change_intervals']['argv']
    assert str(by['family_four_models']['outputs'][0]) in by['family_state_clusters']['argv']
    assert str(by['threshold_sensitivity']['outputs'][1]) in by['family_state_clusters']['argv']
    assert str(by['family_state_clusters']['outputs'][0]) in by['family_state_clusters_xvla']['argv']
    assert str(by['fixed_statistics_h5']['outputs'][0]) in by['zero_update']['argv']
    assert str(by['reference_masks']['outputs'][0]) in by['adaptation_contrasts']['argv']
    for step in steps:
        for token in step.get('argv', [])[:1]:
            assert Path(token).is_file(), token
    assert by['suite_inversion']['argv'][-2:] == ['--bootstrap-replicates', '20000']
    assert by['fixed_statistics_h5']['mask_sizes'] and by['zero_update']['mask_sizes']


def test_plan_skips_steps_whose_inputs_are_incomplete(tmp_path):
    driver = analyze.Driver(tmp_path / 'ws', tmp_path / 'out')
    steps = {s['name']: s for s in driver.plan(manifest(complete_parts=('state_default',), complete_groups=('C2',)))}
    assert steps['certification']['ok'] and steps['family_state_clusters']['ok']
    for name in ('horizon_support', 'gap_change_intervals', 'h5_pi05', 'adaptation_contrasts',
                 'fixed_statistics_h5', 'zero_update'):
        assert not steps[name]['ok'] and steps[name]['reason']
    steps = {s['name']: s for s in driver.plan(manifest(complete_groups=('C3', 'C4', 'BREADTH')))}
    assert not steps['reference_masks']['ok'] and 'C2' in steps['reference_masks']['reason']


def test_replicates_override_reaches_every_bootstrap(tmp_path):
    driver = analyze.Driver(tmp_path / 'ws', tmp_path / 'out', replicates=250)
    steps = {s['name']: s for s in driver.plan(manifest())}
    for name in ('suite_inversion', 'family_four_models', 'family_state_clusters', 'family_state_clusters_xvla'):
        assert ['--bootstrap-replicates', '250'] == steps[name]['argv'][-2:]
    for name in ('adaptation_contrasts', 'fixed_statistics_h5', 'fixed_statistics_h10', 'zero_update'):
        assert ['--replicates', '250'] == steps[name]['argv'][-2:]


def test_dry_run_prints_the_plan_without_an_export(tmp_path):
    result = subprocess.run([sys.executable, str(REPO / 'experiments' / 'states' / 'analyze.py'),
                             '--out', str(tmp_path / 'out'), '--dry-run'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count('PLAN ') == 16 and 'build_reference_masks.py' in result.stdout


def test_help_of_every_entry_point():
    scripts = [REPO / 'experiments' / 'states' / 'analyze.py',
               REPO / 'experiments' / 'states' / 'export' / 'pin_export.py',
               REPO / 'experiments' / 'states' / 'export' / 'pin_parser_gate.py',
               REPO / 'experiments' / 'states' / 'scratch' / 'pin_cert_runner.py',
               REPO / 'experiments' / 'states' / 'scratch' / 'pin_cert_validate.py']
    scripts += sorted((REPO / 'experiments' / 'states' / 'analysis').glob('build_*.py'))
    scripts += [REPO / 'experiments' / 'states' / 'analysis' / 'merge_xvla_support.py']
    for script in scripts:
        result = subprocess.run([sys.executable, str(script), '--help'], capture_output=True, text=True)
        assert result.returncode == 0, (script, result.stderr)
