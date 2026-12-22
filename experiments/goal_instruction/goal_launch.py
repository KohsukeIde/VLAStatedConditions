#!/usr/bin/env python3
"""Cell-to-CLI-argument mapping for the LIBERO-Goal instruction-swap experiment.

The portable subset of the cluster submission controller: the population of (policy, condition,
task) cells, the pure function that turns one cell into the exact environment assignments
run_libero_eval.sh needs, and where its output directory lives. The PBS submission, account-capacity
accounting, deadline watcher and node exclusion the cluster controller also had are cluster-
reliability and campaign-tracking plumbing, not part of what produced the reported numbers, and are
not included here. run_goal_instruction.py uses this module directly.
"""
from pathlib import Path
import shlex

from eval_goal_instruction import POLICIES


def full_cells():
    return [(p, c, t) for group in (('orig', 'wrong'), ('sfx2', 'sfx8'), ('empty',))
            for p in POLICIES for c in group for t in range(10)]


def assignments(cell, smoke=False):
    p, c, t = cell
    return dict(POLICY=p, POLICY_PATH='ckpts/' + p,
        BACKBONE='smolvla' if p in ('smolvla', 'smolvla_plus') else '',
        RENAME_MAP_JSON='{"observation.images.image2": "observation.images.wrist_image"}'
                        if p == 'molmoact2' else '',
        SUITE='libero_goal', FIRST=str(t), LAST=str(t), EPISODES='2' if smoke else '50', SEED='0',
        ARM=('goalsmoke_' if smoke else 'goalinstr_') + c,
        EVAL_SCRIPT='eval_goal_instruction.py', GOAL_CONDITION=c)


def manifest_line(cell, smoke=False):
    return ' '.join(k + '=' + shlex.quote(v) for k, v in assignments(cell, smoke).items())


def cell_from_line(line):
    values = dict(w.split('=', 1) for w in shlex.split(line))
    return values['POLICY'], values['ARM'], int(values['FIRST']), int(values['LAST'])


def cell_dir(root, cell, smoke=False):
    p, c, t = cell
    return Path(root) / 'results/eval/libero/libero_goal' / p / (
        ('goalsmoke_' if smoke else 'goalinstr_') + c) / ('chunk_%d_%d' % (t, t))
