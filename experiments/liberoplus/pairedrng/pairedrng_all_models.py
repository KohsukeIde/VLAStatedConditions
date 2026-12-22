"""Shipped-horizon replication report; strict roster checks and paired bootstraps."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from make_pairedrng_worklist import MODELS, SUITES, SEEDS, read_ids

REPLICATES, BOOTSTRAP_SEED = 10000, 20260924


def outcomes(path):
    result = {}
    for row in json.loads(path.read_text())['per_task']:
        tid = row['task_id']
        values = row['metrics']['successes']
        if type(tid) is not int or tid in result or len(values) != 1:
            raise ValueError(f'{path}: duplicate/invalid instance or not exactly one episode')
        value = values[0]
        if not isinstance(value, (bool, int, float)) or value not in (0, 1):
            raise ValueError(f'{path}: outcome must be boolean or 0/1')
        result[tid] = int(value)
    return result


def load(results, suite, model, seed, condition, ids):
    root = Path(results) / 'eval/pairedrng' / suite
    directory = root / f'{model}_seed{seed}' / condition
    paths = sorted(directory.glob('chunk_*/eval_info.json'))
    if not paths:
        # Explicit compatibility with the original r1/r2/r3, chunk_sel100 schema.
        legacy = root / f'{model}_r{SEEDS.index(seed)+1}' / condition / 'chunk_sel100/eval_info.json'
        if not legacy.is_file():
            raise ValueError(f'missing replication: {directory} (and no legacy cell)')
        paths = [legacy]
    merged = {}
    for path in paths:
        data = outcomes(path)
        if merged.keys() & data.keys():
            raise ValueError(f'{path}: overlapping instance slices')
        merged.update(data)
    if set(merged) != set(ids):
        raise ValueError(f'{directory}: expected exactly the fixed 100-instance roster')
    return np.array([merged[i] for i in ids], dtype=float)


def summarize(shipped, repaired, groups, seed=BOOTSTRAP_SEED):
    """Arrays are seed x instance; each group contains one suite's instance positions.

    Instance bootstrap keeps all seeds paired, stratifies by suite. Seed bootstrap
    keeps the complete instance roster fixed. These are separate uncertainty sources.
    """
    if shipped.shape != repaired.shape or shipped.ndim != 2 or shipped.shape[0] != 3:
        raise ValueError('expected matching arrays of three seeds by instances')
    rng = np.random.default_rng(seed)
    idx = np.concatenate([g[rng.integers(len(g), size=(REPLICATES, len(g)))] for g in groups], axis=1)
    diff = repaired - shipped
    seed_idx = rng.integers(3, size=(REPLICATES, 3))
    ci = lambda values: np.percentile(values, [2.5, 97.5]).tolist()
    per_seed = []
    for i, replicate in enumerate(SEEDS):
        per_seed.append(dict(seed=replicate, shipped_pct=float(100 * shipped[i].mean()),
                             repaired_pct=float(100 * repaired[i].mean()),
                             effect_pp=float(100 * diff[i].mean()),
                             instance_ci95=ci(100 * diff[i][idx].mean(axis=1))))
    effects = 100 * diff.mean(axis=1)
    return dict(n_instances=shipped.shape[1], per_seed=per_seed,
                shipped_pct=float(100 * shipped.mean()), repaired_pct=float(100 * repaired.mean()),
                effect_pp=float(effects.mean()), across_seed_sd_pp=float(effects.std(ddof=1)),
                instance_ci95=ci(100 * diff.mean(axis=0)[idx].mean(axis=1)),
                seed_ci95=ci(effects[seed_idx].mean(axis=1)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, default=Path(os.environ.get('WORK_ROOT', '.')) / 'results')
    ap.add_argument('--ids-dir', type=Path, default=os.environ.get('PAIREDRNG_IDS_DIR'))
    ap.add_argument('--out', type=Path, help='plain-text report; JSON uses the same stem')
    args = ap.parse_args(argv)
    ids_dir = args.ids_dir or args.results
    ids = {s: read_ids(ids_dir, s) for s in SUITES}
    rows = []
    lines = ['model suite seed shipped_% repaired_% effect_pp instance_95% seed_95% across_seed_SD_pp']
    for model in MODELS:
        suite_arrays = []
        for suite in SUITES:
            a, b = [np.stack([load(args.results, suite, model, seed, condition, ids[suite])
                             for seed in SEEDS]) for condition in ('shipped', 'repaired')]
            suite_arrays.append((a, b))
            rows.append(dict(model=model, suite=suite,
                             **summarize(a, b, [np.arange(100)])))
        a, b = [np.concatenate([pair[i] for pair in suite_arrays], axis=1) for i in (0, 1)]
        rows.append(dict(model=model, suite='all', **summarize(a, b,
                         [np.arange(i*100, (i+1)*100) for i in range(4)])))
    for row in rows:
        for entry in row['per_seed'] + [dict(row, seed='pooled')]:
            lines.append(f"{row['model']} {row['suite']} {entry['seed']} "
                         f"{entry['shipped_pct']:.2f} {entry['repaired_pct']:.2f} {entry['effect_pp']:+.2f} "
                         f"{entry['instance_ci95']} {entry.get('seed_ci95', '-')} "
                         f"{entry.get('across_seed_sd_pp', '-')}")
    out = args.out or args.results / 'pairedrng_all_models.txt'
    if out.suffix == '.json':
        raise ValueError('--out must be a text path, not .json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n')
    out.with_suffix('.json').write_text(json.dumps(dict(rows=rows, bootstrap=dict(
        replicates=REPLICATES, seed=BOOTSTRAP_SEED,
        instances='paired across conditions and seeds, stratified by suite',
        seeds='paired across conditions, roster fixed')), indent=2) + '\n')
    print(out.read_text(), end='')


if __name__ == '__main__':
    main()
