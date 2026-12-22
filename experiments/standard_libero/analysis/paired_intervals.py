#!/usr/bin/env python3
"""Paired 95% intervals between two pinned arms of the same model and suite.

Input: the JSONL that `pinned_aggregate.py --format episodes` prints (one episode per line:
policy, suite, arm, horizon, default_horizon, suffix_words, task, state, success, ...).

A contrast is B minus A on the 500 (task, state) units both arms evaluated. The interval is a
percentile bootstrap over units stratified by task (the 50 states of each task resampled with
replacement), the same resampled units for both arms, 10,000 replicates, numpy default_rng(20260924);
the stratified-index construction is the one in build_goal_instruction.py (included in this repository).
It describes sensitivity to the state composition within the ten fixed tasks, not task sampling or
repeated policy runs.

  python3 paired_intervals.py episodes.jsonl --pairs default:h10 > default_vs_h10.json
  python3 paired_intervals.py episodes.jsonl --pairs k0:k2 k0:k8 k0:k32 > suffix_vs_k0.json

Arm labels: default, h5, h10, h25 (pinned arm by horizon) and k0, k2, k8, k32 (pinsfx arms).
"""
import argparse
import json
import sys
from collections import defaultdict

import numpy as np

SEED, REPLICATES = 20260924, 10000


def arm_label(row):
    """pinned_aggregate --format episodes: horizon is null for the default arm, else 5/10/25."""
    if row['arm'].startswith('pinsfx'):
        return 'k%d' % row['suffix_words']
    return 'default' if row['horizon'] is None else 'h%d' % row['horizon']


def strata_indices(units, replicates=REPLICATES, seed=SEED):
    rng = np.random.default_rng(seed)
    groups = [np.array([i for i, u in enumerate(units) if u[0] == task]) for task in sorted({u[0] for u in units})]
    return np.concatenate([g[rng.integers(0, len(g), size=(replicates, len(g)))] for g in groups], axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('episodes')
    ap.add_argument('--pairs', nargs='+', required=True, help='A:B, contrast is B minus A')
    ap.add_argument('--missing', nargs='*', default=[], metavar='POLICY/SUITE/ARM/TASK/STATE',
                    help='recorded missing outcomes (decision B); the pair is taken on the units both arms have')
    args = ap.parse_args()
    arms = defaultdict(dict)
    for line in open(args.episodes):
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r['policy'], r['suite'], arm_label(r))
        unit = (r['task'], r['state'])
        if unit in arms[key]:
            sys.exit('duplicate unit %s in %s' % (unit, key))
        arms[key][unit] = int(bool(r['success']))
    out = []
    for pair in args.pairs:
        a, b = pair.split(':')
        for (policy, suite, lab), units_a in sorted(arms.items()):
            if lab != a or (policy, suite, b) not in arms:
                continue
            units_b = arms[(policy, suite, b)]
            allowed = {(int(m.split('/')[3]), int(m.split('/')[4])) for m in args.missing
                       if m.split('/')[0] == policy and m.split('/')[1] == suite and m.split('/')[2] in (a, b)}
            dropped = sorted((set(units_a) ^ set(units_b)))
            if dropped and set(dropped) <= allowed and len(set(units_a) | set(units_b)) == 500:
                common = set(units_a) & set(units_b)
                units_a = {u: v for u, v in units_a.items() if u in common}
                units_b = {u: v for u, v in units_b.items() if u in common}
            if set(units_a) != set(units_b) or len(units_a) != 500 - len(dropped if set(dropped) <= allowed else []):
                out.append(dict(policy=policy, suite=suite, a=a, b=b, error='unmatched or incomplete units',
                                n_a=len(units_a), n_b=len(units_b)))
                continue
            units = sorted(units_a)
            diff = np.array([units_b[u] - units_a[u] for u in units], dtype=float)
            boot = 100 * diff[strata_indices(units)].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            out.append(dict(policy=policy, suite=suite, a=a, b=b, n=len(units),
                            dropped_units=[list(u) for u in dropped] if dropped else [],
                            rate_a=round(100 * np.mean([units_a[u] for u in units]), 1),
                            rate_b=round(100 * np.mean([units_b[u] for u in units]), 1),
                            delta_pp=round(100 * diff.mean(), 1), ci95=[round(lo, 1), round(hi, 1)],
                            bootstrap=dict(replicates=REPLICATES, seed=SEED, strata='task', unit='(task, state)')))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
