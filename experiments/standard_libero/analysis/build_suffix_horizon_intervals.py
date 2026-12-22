"""Paired bootstrap intervals for the results the paper reports as point values: the neutral-word suffix on standard
LIBERO-Object (Figure 6), the standard-LIBERO horizon grid (Figure 7(a), Table 25) and the SimplerEnv sweep (Table 26).

Resampling unit: the initial state within a task on LIBERO and the episode within a task in SimplerEnv, paired across
the compared settings (suffix length, h). Changes are from 0 words (suffix), from the default h (LIBERO) and from the best
tested h of each configuration (SimplerEnv). Each block starts from its own generator (seed 0), so its intervals do not depend
on the order of the blocks.
10,000 draws, percentile 95% intervals. Usage: python build_suffix_horizon_intervals.py RECORDS_DIR OUT.json
(RECORDS_DIR = reproduce/records/data/pinned)."""
import gzip, json, sys, collections, random
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); out = Path(sys.argv[2]); B = 10000
cell = collections.defaultdict(dict)   # (policy, suite) -> h -> {(task,state): success}
for f in ['B2_episodes.jsonl.gz', 'C1_episodes.jsonl.gz']:
    for line in gzip.open(D / f, 'rt'):
        r = json.loads(line)
        h = r['horizon'] if r['horizon'] is not None else 'default'
        cell[(r['policy'], r['suite'])].setdefault(h, {})[(r['task'], r['state'])] = int(r['success'])
res = {'libero': [], 'simplerenv': []}
rng = np.random.default_rng(0)
def boot(keys_by_task, vals, rng):  # vals: dict h -> dict key -> s ; returns resampled means per h
    tasks = sorted(keys_by_task)
    idx = {t: np.array(keys_by_task[t]) for t in tasks}
    arr = {h: {t: np.array([v[k] for k in keys_by_task[t]]) for t in tasks} for h, v in vals.items()}
    draws = {h: np.zeros(B) for h in vals}
    for t in tasks:
        n = len(keys_by_task[t]); pick = rng.integers(0, n, size=(B, n))
        for h in vals:
            draws[h] += arr[h][t][pick].mean(axis=1) / len(tasks)
    return draws
for (pol, suite), hs in sorted(cell.items()):
    keys = sorted(set.intersection(*[set(v) for v in hs.values()]))
    kbt = collections.defaultdict(list)
    for k in keys: kbt[k[0]].append(k)
    draws = boot(kbt, hs, rng)
    point = {h: 100 * np.mean([hs[h][k] for k in keys]) for h in hs}
    for h in hs:
        lo, hi = np.percentile(100 * draws[h], [2.5, 97.5])
        row = dict(policy=pol, suite=suite, h=h, n=len(keys), rate=round(point[h], 1), lo=round(lo, 1), hi=round(hi, 1))
        if h != 'default':
            d = 100 * (draws[h] - draws['default']); dlo, dhi = np.percentile(d, [2.5, 97.5])
            row.update(diff=round(point[h] - point['default'], 1), dlo=round(dlo, 1), dhi=round(dhi, 1))
        res['libero'].append(row)
res['suffix'] = []
rng = np.random.default_rng(0)
suf = collections.defaultdict(dict)
for line in gzip.open(D / 'B3_episodes.jsonl.gz', 'rt'):
    r = json.loads(line)
    suf[(r['policy'], r['suite'])].setdefault(r['suffix_words'], {})[(r['task'], r['state'])] = int(r['success'])
for (pol, suite), hs in sorted(suf.items()):
    keys = sorted(set.intersection(*[set(v) for v in hs.values()]))
    kbt = collections.defaultdict(list)
    for k in keys: kbt[k[0]].append(k)
    draws = boot(kbt, hs, rng); point = {w: 100 * np.mean([hs[w][k] for k in keys]) for w in hs}
    for w in sorted(hs):
        lo, hi = np.percentile(100 * draws[w], [2.5, 97.5])
        row = dict(policy=pol, suite=suite, words=w, n=len(keys), rate=round(point[w], 1), lo=round(lo, 1), hi=round(hi, 1))
        if w != 0:
            d = 100 * (draws[w] - draws[0]); dlo, dhi = np.percentile(d, [2.5, 97.5])
            row.update(diff=round(point[w] - point[0], 1), dlo=round(dlo, 1), dhi=round(dhi, 1))
        res['suffix'].append(row)
sim = collections.defaultdict(dict)
rng = np.random.default_rng(0)
for line in gzip.open(D / 'RB_simplerenv_episodes.jsonl.gz', 'rt'):
    r = json.loads(line)
    sim[(r['policy'], r['bench'])].setdefault(r['chunk'], {})[(r['task'], r['episode'])] = int(r['success'])
for (pol, bench), hs in sorted(sim.items()):
    keys = sorted(set.intersection(*[set(v) for v in hs.values()]))
    kbt = collections.defaultdict(list)
    for k in keys: kbt[k[0]].append(k)
    draws = boot(kbt, hs, rng); point = {h: 100 * np.mean([hs[h][k] for k in keys]) for h in hs}
    hmax = max(hs, key=lambda h: point[h])
    for h in sorted(hs):
        lo, hi = np.percentile(100 * draws[h], [2.5, 97.5])
        d = 100 * (draws[h] - draws[hmax]); dlo, dhi = np.percentile(d, [2.5, 97.5])
        res['simplerenv'].append(dict(policy=pol, bench=bench, h=h, n=len(keys), rate=round(point[h], 1), lo=round(lo, 1), hi=round(hi, 1),
                                      vs_best_h=hmax, diff=round(point[h] - point[hmax], 1), dlo=round(dlo, 1), dhi=round(dhi, 1)))
out.write_text(json.dumps(res, indent=1)); print('wrote', out)
