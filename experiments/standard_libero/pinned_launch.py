#!/usr/bin/env python3
"""Cell-to-CLI-argument mapping for the pinned standard-LIBERO evaluation.

The pure function that turns one (policy, suite, horizon, suffix_words, task) cell into the exact
environment assignments run_libero_eval.sh needs. run_pinned.py uses it directly; the GPU slot,
the run directory and the LIBERO checkout are added by the driver.
"""
import shlex

from pinned_common import require, population, arm_name


def assignments(cell, smoke=False, extend=False):
    p, s, h, k, t = cell
    return dict(POLICY=p, POLICY_PATH='ckpts/' + p,
        BACKBONE='smolvla' if p in ('smolvla', 'smolvla_plus') else '',
        RENAME_MAP_JSON='{"observation.images.image2": "observation.images.wrist_image"}'
                        if p == 'molmoact2' else '',
        SUITE=s, FIRST=str(t), LAST=str(t), EPISODES=str(population(cell, smoke, extend)), SEED='0',
        ARM=arm_name(k, smoke), HORIZON='' if h is None else str(h),
        SUFFIX_WORDS='' if k is None else '2' if isinstance(k, str) else str(k), PINNED_SELFTEST='', EXTRA_ARGS='', LEROBOT_FORCE_ASYNC='',
        EVAL_SCRIPT='eval_pinned.py')


def manifest_line(cell, smoke=False, extend=False):
    return ' '.join(k + '=' + shlex.quote(v) for k, v in assignments(cell, smoke, extend).items())


def cell_from_line(line):
    v = dict(w.split('=', 1) for w in shlex.split(line))
    return (v['POLICY'], v['SUITE'], int(v['HORIZON']) if v.get('HORIZON') else None,
            int(v['SUFFIX_WORDS']) if v.get('SUFFIX_WORDS') else None, int(v['FIRST']), v['ARM'])
