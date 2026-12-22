#!/usr/bin/env python3
"""Driver for the LIBERO-Goal instruction-swap experiment (five conditions).

Runs every (policy, condition, task) cell through run_libero_eval.sh (shared with the standard-
LIBERO experiment; see ../standard_libero/run_libero_eval.sh) with EVAL_SCRIPT=eval_goal_instruction.py,
using exactly the arguments goal_launch.assignments() derives for that cell: 50 episodes, seed 0,
GOAL_CONDITION in {orig, wrong, sfx2, sfx8, empty}, one cell per GPU at a time.

  WORK_ROOT=... LIBERO_VANILLA_ROOT=... python3 run_goal_instruction.py
  WORK_ROOT=... LIBERO_VANILLA_ROOT=... python3 run_goal_instruction.py --dry-run

A cell whose final output (results/eval/libero/libero_goal/<policy>/goalinstr_<condition>/
chunk_<t>_<t>/goal_episodes.final.json under WORK_ROOT) already exists is skipped, so the driver can
be rerun after an interruption. --dry-run lists every selected cell with its status and the exact
command without starting anything.

Env vars: WORK_ROOT, LIBERO_VANILLA_ROOT (required, see ../standard_libero/run_libero_eval.sh),
TASKS (space-separated task ids, default all ten), CONDITIONS (space-separated subset of
orig/wrong/sfx2/sfx8/empty, default all five), POLICY_FILTER (space-separated subset of the eight
policy names, default all eight), NUM_GPUS (number of parallel cells; default: every visible GPU,
see ../standard_libero/local_gpus.py), CUDA_VISIBLE_DEVICES (the GPUs to use; default: all).
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / 'standard_libero'))
from goal_launch import assignments, cell_dir, full_cells
from local_gpus import slots

ROUTE = HERE.parent / 'standard_libero' / 'run_libero_eval.sh'


def selected_cells(environ=None):
    environ = os.environ if environ is None else environ
    cells = full_cells()
    tasks = environ.get('TASKS')
    if tasks:
        wanted = {int(t) for t in tasks.split()}
        cells = [c for c in cells if c[2] in wanted]
    conditions = environ.get('CONDITIONS')
    if conditions:
        wanted = set(conditions.split())
        cells = [c for c in cells if c[1] in wanted]
    policies = environ.get('POLICY_FILTER')
    if policies:
        wanted = set(policies.split())
        cells = [c for c in cells if c[0] in wanted]
    return cells


def done(root, cell):
    return (cell_dir(root, cell) / 'goal_episodes.final.json').is_file()


def command(cell, gpu):
    env = dict(assignments(cell), CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu))
    return env, ['bash', str(ROUTE)]


def describe(cell, env, argv):
    words = ['%s=%s' % (k, shlex.quote(v)) for k, v in env.items()]
    return ' '.join(words + [shlex.quote(a) for a in argv])


def run_cell(root, cell, gpu):
    env, argv = command(cell, gpu)
    log_name = 'run_goal_instruction_%s_%s_t%s.log' % (cell[0], cell[1], cell[2])
    logs = Path(root) / 'outputs/logs'
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / log_name).open('w') as log:
        return subprocess.Popen(argv, env=dict(os.environ, **env), stdout=log, stderr=subprocess.STDOUT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dry-run', action='store_true', help='list the selected cells and commands; run nothing')
    args = parser.parse_args(argv)
    if not os.environ.get('WORK_ROOT'):
        sys.exit('set WORK_ROOT to a writable run directory')
    if not os.environ.get('LIBERO_VANILLA_ROOT'):
        sys.exit('set LIBERO_VANILLA_ROOT to a vanilla LIBERO checkout')
    root = Path(os.environ['WORK_ROOT'])
    cells = selected_cells()
    devices = slots()
    pending = [c for c in cells if not done(root, c)]
    print('run_goal_instruction: %d cells selected, %d already complete, %d to run, %d parallel slot(s) on GPU(s) %s'
          % (len(cells), len(cells) - len(pending), len(pending), len(devices), ','.join(devices)), flush=True)
    if args.dry_run:
        for i, cell in enumerate(cells):
            env, route = command(cell, devices[i % len(devices)])
            status = 'done' if done(root, cell) else 'run '
            print('%s %s' % (status, describe(cell, env, route)))
        return 0
    failed = []
    for start in range(0, len(pending), len(devices)):
        batch = pending[start:start + len(devices)]
        procs = [(cell, run_cell(root, cell, devices[i])) for i, cell in enumerate(batch)]
        for cell, proc in procs:
            status = proc.wait()
            print('run_goal_instruction: %s status=%d' % (cell, status), flush=True)
            if status != 0:
                failed.append(cell)
    if failed:
        print('run_goal_instruction: %d cell(s) failed: %s' % (len(failed), failed), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
