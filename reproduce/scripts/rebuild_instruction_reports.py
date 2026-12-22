#!/usr/bin/env python3
"""Rebuild instruction reports with the released analysis functions and roster order."""
import gzip
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'experiments/standard_libero/analysis'),
                str(REPO / 'experiments/liberoplus/pairedrng')]
import random_words as rw
import pairedrng_all_models as pr
from paired_intervals import strata_indices, REPLICATES, SEED

ROOT = Path(os.environ['REPRODUCE_OUT'])


def cells(name, fields, unit):
    result = defaultdict(dict)
    with gzip.open(ROOT / 'data/pinned' / name, 'rt') as stream:
        for row in map(json.loads, stream):
            key = tuple(row[f] for f in fields)
            u = tuple(row[f] for f in unit)
            if u in result[key] or row['success'] not in (0, 1):
                raise ValueError('duplicate or invalid outcome: %s %s' % (key, u))
            result[key][u] = row['success']
    return result


def main():
    data = cells('RB_random_words_episodes.jsonl.gz', ('model', 'arm'), ('task', 'state'))
    units = [(t, s) for t in range(10) for s in range(50)]
    indices = strata_indices(units)
    arms = ('pinsfx0', 'pinsfx2', 'rw2d1', 'rw2d2', 'rw2d3')
    assert set(data) == {(m, a) for m in rw.POLICIES for a in arms}
    rows = []
    for model in rw.POLICIES:
        values = {}
        for arm in arms:
            cell = data[model, arm]
            assert set(cell) == set(units), (model, arm)
            values[arm] = np.array([cell[u] for u in units], dtype=float)
        values['random_pooled'] = np.mean([values['rw2d%d' % d] for d in (1, 2, 3)], axis=0)
        for arm, array in values.items():
            rows.append(dict(model=model, arm=arm, **rw.summarize(values['pinsfx0'], array, indices)))
    write('random_words.json', dict(bootstrap=dict(replicates=REPLICATES, seed=SEED,
          unit='state within task; draws kept together'), rows=rows))
    data = cells('RB_pairedrng_episodes.jsonl.gz', ('model', 'suite', 'seed', 'condition'), ('instance',))
    assert set(data) == {(m, s, seed, c) for m in pr.MODELS for s in pr.SUITES
                         for seed in pr.SEEDS for c in ('shipped', 'repaired')}
    ids = {s: pr.read_ids(ROOT / 'source_snapshots', s) for s in pr.SUITES}
    rows = []
    for model in pr.MODELS:
        pairs = []
        for suite in pr.SUITES:
            pair = []
            for condition in ('shipped', 'repaired'):
                arrays = []
                for seed in pr.SEEDS:
                    cell = data[model, suite, seed, condition]
                    assert set(cell) == {(i,) for i in ids[suite]}, (model, suite, seed)
                    arrays.append([cell[i,] for i in ids[suite]])
                pair.append(np.array(arrays, dtype=float))
            pairs.append(pair)
            rows.append(dict(model=model, suite=suite, **pr.summarize(*pair, [np.arange(100)])))
        a, b = [np.concatenate([pair[i] for pair in pairs], axis=1) for i in (0, 1)]
        rows.append(dict(model=model, suite='all', **pr.summarize(a, b,
                    [np.arange(i*100, (i+1)*100) for i in range(4)])))
    write('pairedrng_all.json', dict(rows=rows, bootstrap=dict(
        replicates=pr.REPLICATES, seed=pr.BOOTSTRAP_SEED,
        instances='paired across conditions and seeds, stratified by suite',
        seeds='paired across conditions, roster fixed')))


def write(name, data):
    (ROOT / 'data' / name).write_text(json.dumps(data, indent=2) + '\n')
    print('Rebuilt ' + name)


if __name__ == '__main__':
    main()
