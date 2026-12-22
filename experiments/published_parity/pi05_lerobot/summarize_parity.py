#!/usr/bin/env python3
"""Success rates of the published-parity runs (run_published_parity.sh), one row per suite.

Reads WORK_ROOT/results/eval/libero/<suite>/pi05_h<horizon>/shipped/chunk_0_9/eval_info.json,
the file LeRobot's evaluation loop writes, and prints JSON rows {policy, suite, condition, n,
success_pct} with n the number of episodes (500 per suite) and success_pct the percentage of
successful episodes, rounded to one decimal.

  python3 summarize_parity.py --root WORK_ROOT [--horizon 10] > parity.json
"""
import argparse
import json
from pathlib import Path
import sys

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')


def summarize(root, horizon=10, policy='pi05'):
    rows = []
    for suite in SUITES:
        path = Path(root) / 'results/eval/libero' / suite / ('%s_h%d' % (policy, horizon)) / 'shipped/chunk_0_9/eval_info.json'
        if not path.is_file():
            rows.append(dict(policy=policy, suite=suite, condition='h%d' % horizon, error='missing ' + str(path)))
            continue
        info = json.loads(path.read_text())
        successes = [bool(v) for task in info['per_task'] for v in task['metrics']['successes']]
        rows.append(dict(policy=policy, suite=suite, condition='h%d' % horizon, n=len(successes),
                         success_pct=round(100 * sum(successes) / len(successes), 1)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, required=True, help='the run directory (WORK_ROOT)')
    ap.add_argument('--horizon', type=int, default=10)
    args = ap.parse_args()
    rows = summarize(args.root, args.horizon)
    print(json.dumps(rows, indent=1))
    return 1 if any('error' in r for r in rows) else 0


if __name__ == '__main__':
    sys.exit(main())
