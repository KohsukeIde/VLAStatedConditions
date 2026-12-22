"""Shared population and identities; standard library only, Python 3.9/3.12."""
from pathlib import Path

LIMITS = {'libero_object': 280, 'libero_spatial': 280, 'libero_goal': 300, 'libero_10': 520}
SUITES = ('libero_10', 'libero_object', 'libero_spatial', 'libero_goal')
POLICIES = ('xvla', 'molmoact2', 'pi0', 'smolvla', 'evo1', 'pi05', 'smolvla_plus', 'vlajepa')
SIX = tuple(p for p in POLICIES if p not in ('molmoact2', 'vlajepa'))
DEFAULTS = dict.fromkeys(SIX, 50)
DEFAULTS.update(xvla=30, molmoact2=10, vlajepa=7)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_arm(suite, arm, horizon, k):
    require(suite in LIMITS, 'unknown suite')
    require(horizon is None or type(horizon) is int and horizon in (5, 10, 25), 'invalid HORIZON')
    require(k is None or type(k) is int and k in (0, 2, 8, 32), 'invalid SUFFIX_WORDS')
    if arm in ('rw2d1', 'rw2d2', 'rw2d3'):
        require(k == 2 and suite == 'libero_object' and horizon is None,
                'random words require k=2, Object and shipped horizon')
        return k
    if arm in ('pinned', 'pinsmoke'):
        require(k in (None, 0), 'suffix requires suffix arm')
        return None
    prefix = 'pinsmokesfx' if arm.startswith('pinsmokesfx') else 'pinsfx'
    require(k is not None and arm == prefix + str(k), 'unknown arm or suffix mismatch')
    require(suite == 'libero_object' and horizon is None, 'suffix requires Object without HORIZON')
    return k


def arm_name(k, smoke=False):
    if k in ('rw2d1', 'rw2d2', 'rw2d3'):
        require(not smoke, 'random words have no smoke arm')
        return k
    return ('pinsmoke' if smoke else 'pinned') if k is None else (
        'pinsmokesfx' if smoke else 'pinsfx') + str(k)


def endpoint(policy, horizon):
    return policy if horizon is None else policy + '_h' + str(horizon)


def full_cells(blocks=(1, 2, 3, 4)):
    """Five-field cells; block 5 uses its distinct arm string in the suffix selector slot."""
    require(bool(blocks) and len(set(blocks)) == len(blocks) and set(blocks) <= {1, 2, 3, 4, 5},
            'BLOCKS must select distinct blocks from 1 2 3 4 5')
    cells = []
    for block in (1, 2, 3, 4):
        if block not in blocks:
            continue
        models = SIX if block < 3 else POLICIES if block == 3 else ('molmoact2', 'vlajepa')
        for p in models:
            for s in (('libero_object',) if block == 3 else SUITES):
                for h, k in ([(None, k) for k in (0, 2, 8, 32)] if block == 3 else
                             [(h, None) for h in ((None, 10) if block == 1 else
                                                  (5, 25) if block == 2 else (None,))]):
                    cells.extend((p, s, h, k, t) for t in range(10))
    if 5 in blocks:
        cells.extend((p, 'libero_object', None, 'rw2d%d' % d, t)
                     for p in POLICIES for d in (1, 2, 3) for t in range(10))
    return cells


def smoke_cells():
    return [('pi0', 'libero_10', 25, None, 0), ('xvla', 'libero_spatial', 5, None, 0),
            ('smolvla', 'libero_object', None, 8, 0), ('molmoact2', 'libero_goal', None, None, 0),
            ('evo1', 'libero_object', 25, None, 0), ('pi05', 'libero_10', 10, None, 0),
            ('vlajepa', 'libero_spatial', None, None, 0), ('smolvla_plus', 'libero_object', None, 0, 0)]


def population(cell, smoke=False, extend=False):
    return (8 if extend else 4) if smoke and cell == smoke_cells()[0] else 2 if smoke else 50


def cell_dir(root, cell, smoke=False):
    p, s, h, k, t = cell
    return Path(root) / 'results/eval/libero' / s / endpoint(p, h) / arm_name(k, smoke) / ('chunk_%d_%d' % (t, t))


def arm_key(row):
    return '/'.join((row['policy'], row['suite'], 'default' if row['horizon'] is None else
                     'h' + str(row['horizon']), row['arm']))
