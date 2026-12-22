#!/usr/bin/env python3
"""Write 960 jobs: ten models x four suites x two conditions x three seeds x four slices."""
import argparse
import json
import os
from pathlib import Path
import shlex

HERE = Path(__file__).resolve().parent
SUITES = ('libero_object', 'libero_spatial', 'libero_goal', 'libero_10')
SEEDS = (101, 202, 303)
CONDITIONS = ('shipped', 'repaired')


def policies():
    result = {}
    for line in (HERE.parent / 'matrix/policies.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        parts = line.split(maxsplit=3)
        model, checkpoint, backbone = parts[:3]
        result[model] = dict(checkpoint=checkpoint, backbone='' if backbone == '-' else backbone,
                             rename_map=parts[3] if len(parts) == 4 else '')
    return result


MODELS = tuple(policies()) + ('oft', 'oftplus_sii')


def read_ids(directory, suite):
    payload = json.loads((Path(directory) / f'pairedrng_ids_{suite}.json').read_text())
    ids = payload['ids'] if isinstance(payload, dict) else payload
    if (len(ids) != 100 or len(set(ids)) != 100 or
            any(type(i) is not int or i < 0 for i in ids)):
        raise ValueError(f'{suite}: expected 100 unique nonnegative integer instance ids')
    return ids


def worklist(ids_dir):
    rosters = {s: read_ids(ids_dir, s) for s in SUITES}
    for model in MODELS:
        for suite in SUITES:
            for condition in CONDITIONS:
                for seed in SEEDS:
                    for start in range(0, 100, 25):
                        env = dict(PAIREDRNG_IDS_DIR=str(Path(ids_dir).resolve()), MODEL=model, SUITE=suite, CONDITION=condition,
                                   SEED=str(seed), START=str(start), COUNT='25')
                        # REPO and WORK_ROOT are exported by the caller; pin the supplied roster directory.
                        command = ' '.join(f'{k}={shlex.quote(v)}' for k, v in env.items())
                        command += ' bash "$REPO/experiments/liberoplus/pairedrng/run_pairedrng.sh"'
                        yield dict(model=model, suite=suite, condition=condition, seed=seed,
                                   start=start, count=25, ids=rosters[suite][start:start+25], command=command)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ids-dir', type=Path, default=os.environ.get('PAIREDRNG_IDS_DIR'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    directory = a.ids_dir or Path(os.environ['WORK_ROOT']) / 'results'
    a.out.write_text(''.join(json.dumps(row) + '\n' for row in worklist(directory)))


if __name__ == '__main__':
    main()
