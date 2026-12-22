"""fold/build_eval_table.py on a synthetic run directory, and run_analysis.sh in work-root mode over it."""
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LP = os.path.join(REPO_ROOT, "experiments", "liberoplus")


def chunk(root, policy, cond, first, last, success):
    d = os.path.join(root, "results", "eval", "libero_plus", "libero_object", policy, cond, "chunk_%d_%d" % (first, last))
    os.makedirs(d)
    per = [{"task_id": i, "metrics": {"successes": [bool(success(i))]}} for i in range(first, last + 1)]
    json.dump({"per_task": per}, open(os.path.join(d, "eval_info.json"), "w"))


def test_build_eval_table(tmp_path):
    root = str(tmp_path)
    chunk(root, "pi0", "shipped", 0, 3, lambda i: i % 2 == 0)
    chunk(root, "pi0", "shipped", 4, 5, lambda i: True)
    chunk(root, "pi0", "repaired", 0, 5, lambda i: i < 3)
    chunk(root, "pi0", "repaired_superseded", 0, 5, lambda i: False)   # any other condition directory is ignored
    chunk(root, "pi0_h10", "shipped", 0, 1, lambda i: True)
    out = tmp_path / "results"
    r = subprocess.run([sys.executable, os.path.join(LP, "fold", "build_eval_table.py"), "--eval-root", os.path.join(root, "results", "eval"),
                        "--out-dir", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(open(out / "eval_table_libero_plus_libero_object.csv")))
    assert [r_["instance"] for r_ in rows] == ["0", "1", "2", "3", "4", "5"]
    assert set(rows[0].keys()) == {"instance", "pi0", "pi0_cleanlang", "pi0_h10"}
    assert [r_["pi0"] for r_ in rows] == ["1", "0", "1", "0", "1", "1"]
    assert [r_["pi0_cleanlang"] for r_ in rows] == ["1", "1", "1", "0", "0", "0"]
    assert [r_["pi0_h10"] for r_ in rows] == ["1", "1", "", "", "", ""]


def test_run_analysis_work_root(tmp_path):
    root = str(tmp_path)
    chunk(root, "pi0", "shipped", 0, 5, lambda i: i % 2 == 0)
    chunk(root, "pi0", "repaired", 0, 5, lambda i: i < 3)
    res = tmp_path / "results"
    res.mkdir(exist_ok=True)
    # labels present for every suite, so the LIBERO import step is skipped
    for suite in ["libero_object", "libero_spatial", "libero_goal", "libero_10"]:
        with open(res / ("labels_%s.csv" % suite), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["instance", "task", "factor", "bddl", "instruction_polluted", "language"])
            for i in range(6):
                w.writerow([i, "do_task", "view+initstate", "do_task_view_%d.bddl" % i, 1, "do task view %d 1" % i])
    env = dict(os.environ, PYTHON=sys.executable)
    env.pop("WORK_ROOT", None)
    r = subprocess.run(["bash", os.path.join(LP, "run_analysis.sh"), "--work-root", root, "--out", str(tmp_path / "analysis")],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "labels present" in r.stdout and "no OpenVLA-OFT logs" in r.stdout
    assert "a suite's table is missing" in r.stdout   # only Object ran, so the four-suite steps are skipped
    pc = list(csv.DictReader(open(tmp_path / "analysis" / "paired_counts.csv")))
    assert len(pc) == 1 and (pc[0]["policy"], pc[0]["n"], pc[0]["shipped_successes"], pc[0]["repaired_successes"]) == ("pi0", "6", "3", "3")
    assert (tmp_path / "analysis" / "repair_census.txt").is_file()
