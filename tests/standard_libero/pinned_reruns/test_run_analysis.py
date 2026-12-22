"""run_analysis.sh end to end on a synthetic run directory (needs numpy for the paired intervals)."""
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip('numpy')
from conftest import make_cell, SCRATCH


def run(args, env=None):
    return subprocess.run(['bash', str(SCRATCH / 'run_analysis.sh'), *args], env=env or dict(os.environ, PYTHON=sys.executable),
                          capture_output=True, text=True)


def test_driver_from_run_directory_and_from_episodes(tmp_path):
    for h, k in ((None, None), (10, None), (None, 0), (None, 8)):
        for t in range(10):
            make_cell(tmp_path, ('pi05', 'libero_object', h, k, t))
    out = tmp_path / 'out'
    result = run(['--out-dir', str(out), '--root', str(tmp_path), '--blocks', '1 3'])
    assert result.returncode == 0, result.stderr + result.stdout
    assert 'incomplete' in result.stderr  # the other arms of blocks 1 and 3 were not run
    assert 'endpoint order changes skipped' in result.stdout
    assert sum(1 for _ in (out / 'episodes.jsonl').open()) == 2000
    rates = {(r['suite'], r['policy']): r for r in json.loads((out / 'endpoint_rates.json').read_text())}
    assert rates[('libero_object', 'pi05')]['success_pct'] == 50.0 and rates[('libero_object', 'pi05_h10')]['n'] == 500
    assert 'incomplete' in rates[('libero_object', 'pi05_h5')]
    suffix = {(r['policy'], r['suffix_words']): r for r in json.loads((out / 'suffix_rates.json').read_text())}
    assert suffix[('pi05', 8)]['delta_pp'] == 0.0 and 'incomplete' in suffix[('pi05', 2)]
    paired = json.loads((out / 'paired_default_vs_h10.json').read_text())
    assert [(r['policy'], r['suite'], r['n'], r['delta_pp']) for r in paired] == [('pi05', 'libero_object', 500, 0.0)]
    assert json.loads((out / 'paired_default_vs_h5_h25.json').read_text()) == []
    k = json.loads((out / 'paired_k0_vs_k.json').read_text())
    assert [(r['a'], r['b']) for r in k] == [('k0', 'k8')]
    assert not (out / 'horizon_endpoint_numbers.tex').exists()
    # The same estimates from the episodes file alone.
    again = tmp_path / 'again'
    result = run(['--out-dir', str(again), '--episodes', str(out / 'episodes.jsonl')])
    assert result.returncode == 0, result.stderr + result.stdout
    for name in ('endpoint_rates.json', 'suffix_rates.json', 'paired_default_vs_h10.json', 'paired_k0_vs_k.json'):
        assert (again / name).read_text() == (out / name).read_text()
    assert run(['--out-dir', str(again)]).returncode == 2
    assert run(['--out-dir', str(again), '--root', str(tmp_path), '--episodes', str(out / 'episodes.jsonl')]).returncode == 2
    missing = dict(os.environ, PYTHON=sys.executable)
    missing.pop('LIBERO_VANILLA_ROOT', None)
    assert 'LIBERO_VANILLA_ROOT' in run(['--out-dir', str(again), '--root', str(tmp_path)], env=missing).stderr
