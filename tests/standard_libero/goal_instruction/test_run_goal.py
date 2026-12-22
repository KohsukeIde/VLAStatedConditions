"""run_goal_instruction.py: cell selection, skip-if-done and the dry run."""
import os
import subprocess
import sys

import goal_launch
import run_goal_instruction as run
from conftest import SCRATCH


def test_selected_cells_and_done(tmp_path):
    env = {'CONDITIONS': 'wrong', 'POLICY_FILTER': 'xvla', 'TASKS': '0 1'}
    cells = run.selected_cells(env)
    assert cells == [('xvla', 'wrong', 0), ('xvla', 'wrong', 1)]
    directory = goal_launch.cell_dir(tmp_path, cells[0])
    directory.mkdir(parents=True)
    (directory / 'goal_episodes.final.json').write_text('{}')
    assert run.done(tmp_path, cells[0]) and not run.done(tmp_path, cells[1])
    env, argv = run.command(cells[1], '2')
    assert env['CUDA_VISIBLE_DEVICES'] == env['MUJOCO_EGL_DEVICE_ID'] == '2'
    assert env['GOAL_CONDITION'] == 'wrong' and env['FIRST'] == '1' and argv[-1].endswith('run_libero_eval.sh')


def test_dry_run_lists_cells_and_commands(tmp_path):
    cells = run.selected_cells({'CONDITIONS': 'empty', 'POLICY_FILTER': 'pi0', 'TASKS': '0 1'})
    directory = goal_launch.cell_dir(tmp_path, cells[0])
    directory.mkdir(parents=True)
    (directory / 'goal_episodes.final.json').write_text('{}')
    env = dict(os.environ, WORK_ROOT=str(tmp_path), LIBERO_VANILLA_ROOT=str(tmp_path), CONDITIONS='empty',
               POLICY_FILTER='pi0', TASKS='0 1', CUDA_VISIBLE_DEVICES='0')
    env.pop('NUM_GPUS', None)
    result = subprocess.run([sys.executable, str(SCRATCH / 'run_goal_instruction.py'), '--dry-run'], env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == 'run_goal_instruction: 2 cells selected, 1 already complete, 1 to run, 1 parallel slot(s) on GPU(s) 0'
    assert lines[1].startswith('done ') and 'GOAL_CONDITION=empty' in lines[1]
    assert lines[2].startswith('run ') and 'FIRST=1' in lines[2] and 'EVAL_SCRIPT=eval_goal_instruction.py' in lines[2]
    assert not (tmp_path / 'outputs').exists()
