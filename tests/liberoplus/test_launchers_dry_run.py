"""The launchers enumerate the right cells, skip finished ones and print exact commands under DRY_RUN=1."""
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LP = os.path.join(REPO_ROOT, "experiments", "liberoplus")


def sh(script, env, *args):
    e = dict(os.environ)
    e.pop("CUDA_VISIBLE_DEVICES", None)
    e.update(env)
    return subprocess.run(["bash", script] + list(args), env=e, capture_output=True, text=True)


def cells(out):
    return [l for l in out.splitlines() if "run_eval.sh" in l or "run_oft_plus.sh" in l]


def test_matrix_enumerates_and_skips(tmp_path):
    env = {"WORK_ROOT": str(tmp_path), "LIBERO_PLUS_ROOT": str(tmp_path), "DRY_RUN": "1",
           "SUITES": "libero_object", "CONDS": "shipped", "CHUNK": "1000", "NUM_GPUS": "2"}
    r = sh(os.path.join(LP, "matrix", "run_matrix.sh"), env, "pi0")
    assert r.returncode == 0, r.stderr
    c = cells(r.stdout)
    assert len(c) == 3  # 2518 instances in chunks of 1000
    assert "FIRST=2000 LAST=2517" in c[-1] and "POLICY_PATH=%s/ckpts/pi0" % tmp_path in c[0]
    assert "DRY_RUN: 3 cell(s) over 2 slot(s)" in r.stdout
    done = tmp_path / "results/eval/libero_plus/libero_object/pi0/shipped/chunk_0_999"
    done.mkdir(parents=True)
    (done / "eval_info.json").write_text("{}")
    r = sh(os.path.join(LP, "matrix", "run_matrix.sh"), env, "pi0")
    assert len(cells(r.stdout)) == 2
    # horizon tag and the four-column roster line (explicit rename map)
    r = sh(os.path.join(LP, "matrix", "run_matrix.sh"), env, "molmoact2", "10")
    c = cells(r.stdout)
    assert len(c) == 3 and "HORIZON=10" in c[0] and "RENAME_MAP_JSON=" in c[0] and "wrist_image" in c[0]


def test_run_eval_dry_run_and_skip(tmp_path):
    env = {"WORK_ROOT": str(tmp_path), "LIBERO_PLUS_ROOT": str(tmp_path), "DRY_RUN": "1", "POLICY": "xvla",
           "POLICY_PATH": "ckpts/xvla", "SUITE": "libero_goal", "CONDITION": "repaired", "FIRST": "0", "LAST": "1"}
    r = sh(os.path.join(LP, "eval", "run_eval.sh"), env)
    assert r.returncode == 0, r.stderr
    line = [l for l in r.stdout.splitlines() if l.startswith("DRY_RUN")][0]
    assert "eval_clean_instruction.py" in line and "--env.task_ids=\\[0\\,1\\]" in line
    assert "--env.control_mode=absolute" in line and "--seed=0" in line and "--eval.n_episodes=1" in line
    assert "MUJOCO_EGL_DEVICE_ID=0" in line
    done = tmp_path / "results/eval/libero_plus/libero_goal/xvla/repaired/chunk_0_1"
    done.mkdir(parents=True)
    (done / "eval_info.json").write_text("{}")
    r = sh(os.path.join(LP, "eval", "run_eval.sh"), env)
    assert r.returncode == 0 and "EVAL_SKIP" in r.stdout


def test_oft_matrix_dry_run(tmp_path):
    env = {"WORK_ROOT": str(tmp_path), "LIBERO_PLUS_ROOT": str(tmp_path), "OPENVLA_OFT_ROOT": str(tmp_path),
           "DRY_RUN": "1", "NUM_GPUS": "1"}
    r = sh(os.path.join(LP, "oft", "run_oft_plus_matrix.sh"), env, "oft", "libero_spatial", "1000")
    assert r.returncode == 0, r.stderr
    c = cells(r.stdout)
    assert len(c) == 6 and c[0].startswith("LABEL=oft SUITE=libero_spatial LIBERO_TREE=plus CONDITION=shipped FIRST=0 LAST=999")
    # a finished chunk (one Success line per instance) is skipped
    d = tmp_path / "results/eval_oft/plus/libero_spatial/oft/shipped/chunk_2000_2401"
    d.mkdir(parents=True)
    (d / "EVAL-x-2026_01_01-00_00_00.txt").write_text("Success: True\n" * 402)
    r = sh(os.path.join(LP, "oft", "run_oft_plus_matrix.sh"), env, "oft", "libero_spatial", "1000")
    assert len(cells(r.stdout)) == 5


def test_run_oft_plus_needs_local_checkpoint(tmp_path):
    env = {"WORK_ROOT": str(tmp_path), "LIBERO_PLUS_ROOT": str(tmp_path), "OPENVLA_OFT_ROOT": str(tmp_path),
           "DRY_RUN": "1", "LABEL": "oft", "SUITE": "libero_object", "FIRST": "0", "LAST": "15"}
    r = sh(os.path.join(LP, "oft", "run_oft_plus.sh"), env)
    assert r.returncode == 2 and "ckpts/openvla_oft_libero_object" in r.stderr
    (tmp_path / "ckpts" / "openvla_oft_libero_object").mkdir(parents=True)
    r = sh(os.path.join(LP, "oft", "run_oft_plus.sh"), env)
    assert r.returncode == 0, r.stderr
    assert "oft_eval_range.py" in r.stdout and "FIRST=0 LAST=15 CONDITION=shipped" in r.stdout


def test_padded_dry_run(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    for suite in ["libero_object", "libero_spatial", "libero_goal", "libero_10"]:
        (results / ("pairedrng_ids_%s.json" % suite)).write_text(json.dumps({"suite": suite, "ids": list(range(100))}))
    env = {"WORK_ROOT": str(tmp_path), "LIBERO_PLUS_ROOT": str(tmp_path), "DRY_RUN": "1", "SUITES": "libero_10"}
    r = sh(os.path.join(LP, "padded", "run_padded.sh"), env)
    assert r.returncode == 0, r.stderr
    c = cells(r.stdout)
    assert len(c) == 6  # two policies x three replicate seeds
    assert "LEROBOT_INSTANCE_SEED=101" in c[0] and "CONDITION=padded" in c[0] and "CHUNK_TAG=sel100" in c[0]
    assert "OUT_SUFFIX=_r3" in c[-1] and "LEROBOT_INSTANCE_SEED=303" in c[-1]


def test_run_oft_vanilla_dry_run(tmp_path):
    (tmp_path / "ckpts" / "openvla_oft_libero_10").mkdir(parents=True)
    env = {"WORK_ROOT": str(tmp_path), "LIBERO_VANILLA_ROOT": str(tmp_path), "OPENVLA_OFT_ROOT": str(tmp_path),
           "DRY_RUN": "1", "SUITE": "libero_10"}
    r = sh(os.path.join(REPO_ROOT, "experiments", "published_parity", "run_oft_vanilla.sh"), env)
    assert r.returncode == 0, r.stderr
    assert "--num_trials_per_task 50" in r.stdout and "--seed 7" in r.stdout and "run_libero_eval.py" in r.stdout
