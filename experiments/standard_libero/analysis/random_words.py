#!/usr/bin/env python3
"""Validate block 3 controls and block 5; paired task-stratified bootstrap (10,000 draws)."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pinned_common import POLICIES
from pinned_aggregate import load_cell
from paired_intervals import strata_indices, REPLICATES, SEED


def summarize(control, treated, indices):
    delta = treated - control
    return dict(n_states=len(control), success_pct=float(100 * treated.mean()),
                control_pct=float(100 * control.mean()), delta_pp=float(100 * delta.mean()),
                success_ci95=np.percentile(100 * treated[indices].mean(axis=1), [2.5, 97.5]).tolist(),
                delta_ci95=np.percentile(100 * delta[indices].mean(axis=1), [2.5, 97.5]).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()
    units = [(t, e) for t in range(10) for e in range(50)]
    indices = strata_indices(units)
    rows = []
    lines = ['model arm success_% delta_pp paired_95%_CI']
    for policy in POLICIES:
        outcomes = {}
        for arm in (0, 2, 'rw2d1', 'rw2d2', 'rw2d3'):
            records = []
            for task in range(10):
                rec, _, _ = load_cell(args.root, (policy, 'libero_object', None, arm, task))
                records.extend(rec)
            outcomes[arm] = np.array([r['success'] for r in records], dtype=float)
        outcomes['random_pooled'] = np.mean([outcomes[f'rw2d{d}'] for d in (1, 2, 3)], axis=0)
        for arm, values in outcomes.items():
            label = f'pinsfx{arm}' if isinstance(arm, int) else arm
            row = dict(model=policy, arm=label, **summarize(outcomes[0], values, indices))
            rows.append(row)
            lines.append(f"{policy:14} {label:14} {row['success_pct']:6.2f} {row['delta_pp']:+7.2f} "
                         f"[{row['delta_ci95'][0]:+.2f}, {row['delta_ci95'][1]:+.2f}]")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'random_words.json').write_text(json.dumps(dict(
        bootstrap=dict(replicates=REPLICATES, seed=SEED, unit='state within task; draws kept together'),
        rows=rows), indent=2) + '\n')
    table = '\n'.join(lines) + '\n'
    (args.out_dir / 'random_words.txt').write_text(table)
    print(table, end='')


if __name__ == '__main__':
    main()
