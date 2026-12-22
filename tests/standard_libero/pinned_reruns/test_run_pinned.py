"""run_pinned.py: cell selection, skip-if-done, GPU slots and the dry run."""
import os
import subprocess
import sys

import local_gpus
import run_pinned
from pinned_common import cell_dir
from conftest import SCRATCH


def test_visible_devices_and_slots():
    assert local_gpus.visible_devices({'CUDA_VISIBLE_DEVICES': '2,3'}) == ['2', '3']
    assert local_gpus.slots({'CUDA_VISIBLE_DEVICES': '0,1,2', 'NUM_GPUS': '2'}) == ['0', '1']
    assert local_gpus.slots({'CUDA_VISIBLE_DEVICES': '5', 'NUM_GPUS': '4'}) == ['5']
    assert local_gpus.slots({'CUDA_VISIBLE_DEVICES': '0', 'NUM_GPUS': '0'}) == ['0']


def test_selected_cells_and_done(tmp_path):
    env = {'BLOCKS': '4', 'TASKS': '0 1', 'CELL_FILTER': 'molmoact2 libero_10'}
    cells = run_pinned.selected_cells(env)
    assert cells == [('molmoact2', 'libero_10', None, None, 0), ('molmoact2', 'libero_10', None, None, 1)]
    directory = cell_dir(tmp_path, cells[0])
    directory.mkdir(parents=True)
    (directory / 'pinned_episodes.final.json').write_text('{}')
    assert run_pinned.done(tmp_path, cells[0]) and not run_pinned.done(tmp_path, cells[1])
    env, argv = run_pinned.command(cells[1], '3')
    assert env['CUDA_VISIBLE_DEVICES'] == env['MUJOCO_EGL_DEVICE_ID'] == '3'
    assert env['POLICY'] == 'molmoact2' and env['FIRST'] == '1' and argv[-1].endswith('run_libero_eval.sh')


def test_dry_run_lists_cells_and_commands(tmp_path):
    cells = run_pinned.selected_cells({'BLOCKS': '4', 'TASKS': '0 1', 'CELL_FILTER': 'vlajepa libero_goal'})
    directory = cell_dir(tmp_path, cells[0])
    directory.mkdir(parents=True)
    (directory / 'pinned_episodes.final.json').write_text('{}')
    env = dict(os.environ, WORK_ROOT=str(tmp_path), LIBERO_VANILLA_ROOT=str(tmp_path), BLOCKS='4', TASKS='0 1',
               CELL_FILTER='vlajepa libero_goal', CUDA_VISIBLE_DEVICES='1,2')
    env.pop('NUM_GPUS', None)
    result = subprocess.run([sys.executable, str(SCRATCH / 'run_pinned.py'), '--dry-run'], env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == 'run_pinned: 2 cells selected, 1 already complete, 1 to run, 2 parallel slot(s) on GPU(s) 1,2'
    assert lines[1].startswith('done ') and 'POLICY=vlajepa' in lines[1] and 'CUDA_VISIBLE_DEVICES=1' in lines[1]
    assert lines[2].startswith('run ') and 'FIRST=1' in lines[2] and 'MUJOCO_EGL_DEVICE_ID=2' in lines[2]
    assert lines[2].endswith('run_libero_eval.sh') and 'EVAL_SCRIPT=eval_pinned.py' in lines[2]
    assert not (tmp_path / 'outputs').exists()
