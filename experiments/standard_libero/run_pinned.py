#!/usr/bin/env python3
"""Driver for the fixed-order (pinned) standard-LIBERO evaluation.

Runs every cell of the selected blocks through run_libero_eval.sh with EVAL_SCRIPT=eval_pinned.py,
using exactly the arguments pinned_launch.assignments() derives for that cell (policy, suite,
horizon, suffix arm, task, 50 episodes, seed 0), one cell per GPU at a time.

Blocks (pinned_common.full_cells):
  1  each of pi0, pi0.5, SmolVLA, SmolVLA+, EVO-1, X-VLA at its shipped default and at h=10
  2  the same six models at h=5 and h=25
  3  the suffix test: all eight models (adds MolmoAct2, VLA-JEPA) on libero_object at k in 0,2,8,32
  4  MolmoAct2 and VLA-JEPA at their shipped default (all four suites)
  5  random words: eight models on Object, k=2, three draws (240 cells)
Blocks 1, 2 and 4 are the execution-horizon sweep; block 3 is the instruction-suffix test and reads
FILLER from eval_suffix_instruction.py.

  WORK_ROOT=... LIBERO_VANILLA_ROOT=... BLOCKS="1 2 4" python3 run_pinned.py
  WORK_ROOT=... LIBERO_VANILLA_ROOT=... BLOCKS=3 python3 run_pinned.py
  WORK_ROOT=... LIBERO_VANILLA_ROOT=... python3 run_pinned.py --dry-run

A cell whose final output (results/eval/libero/<suite>/<endpoint>/<arm>/chunk_<t>_<t>/
pinned_episodes.final.json under WORK_ROOT) already exists is skipped, so the driver can be rerun
after an interruption. --dry-run lists every selected cell with its status and the exact command
without starting anything.

Env vars: WORK_ROOT, LIBERO_VANILLA_ROOT (required, see run_libero_eval.sh), BLOCKS (default
"1 2 3 4"), TASKS (space-separated task ids to restrict to, default all ten), CELL_FILTER (optional
"policy suite" pair to restrict to one model/suite, for example "pi05 libero_object"), NUM_GPUS
(number of parallel cells; default: every visible GPU, see local_gpus.py), CUDA_VISIBLE_DEVICES
(the GPUs to use; default: all).
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_gpus import slots
from pinned_common import cell_dir, full_cells, require
from pinned_launch import assignments

HERE = Path(__file__).resolve().parent
ROUTE = HERE / 'run_libero_eval.sh'


def selected_cells(environ=None):
    environ = os.environ if environ is None else environ
    blocks = tuple(int(b) for b in environ.get('BLOCKS', '1 2 3 4').split())
    cells = full_cells(blocks)
    tasks = environ.get('TASKS')
    if tasks:
        wanted = {int(t) for t in tasks.split()}
        cells = [c for c in cells if c[4] in wanted]
    cell_filter = environ.get('CELL_FILTER')
    if cell_filter:
        policy, suite = cell_filter.split()
        cells = [c for c in cells if c[0] == policy and c[1] == suite]
    return cells


def done(root, cell):
    return (cell_dir(root, cell) / 'pinned_episodes.final.json').is_file()


def command(cell, gpu):
    env = dict(assignments(cell), CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu))
    return env, ['bash', str(ROUTE)]


def describe(cell, env, argv):
    words = ['%s=%s' % (k, shlex.quote(v)) for k, v in env.items()]
    return ' '.join(words + [shlex.quote(a) for a in argv])


def run_cell(root, cell, gpu):
    env, argv = command(cell, gpu)
    log_name = 'run_pinned_%s_%s_%s_t%s.log' % (cell[0], cell[1], env['ARM'], cell[4])
    logs = Path(root) / 'outputs/logs'
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / log_name).open('w') as log:
        return subprocess.Popen(argv, env=dict(os.environ, **env), stdout=log, stderr=subprocess.STDOUT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dry-run', action='store_true', help='list the selected cells and commands; run nothing')
    args = parser.parse_args(argv)
    require(os.environ.get('WORK_ROOT'), 'set WORK_ROOT to a writable run directory')
    require(os.environ.get('LIBERO_VANILLA_ROOT'), 'set LIBERO_VANILLA_ROOT to a vanilla LIBERO checkout')
    root = Path(os.environ['WORK_ROOT'])
    cells = selected_cells()
    devices = slots()
    pending = [c for c in cells if not done(root, c)]
    print('run_pinned: %d cells selected, %d already complete, %d to run, %d parallel slot(s) on GPU(s) %s'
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
            print('run_pinned: %s status=%d' % (cell, status), flush=True)
            if status != 0:
                failed.append(cell)
    if failed:
        print('run_pinned: %d cell(s) failed: %s' % (len(failed), failed), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
