"""analysis/paired_counts.py and pairedrng/pairedrng_setup.py on synthetic tables and labels."""
import csv
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LP = os.path.join(REPO_ROOT, "experiments", "liberoplus")
SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]


def write_labels(d, suite, n_tasks=10, per_task=20):
    """n_tasks base tasks x per_task variants; the last variant of each task is a rewritten-language
    instance (instruction_polluted = 0), the rest carry an encoding."""
    with open(os.path.join(d, "labels_%s.csv" % suite), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "task", "factor", "bddl", "instruction_polluted", "language"])
        i = 0
        for t in range(n_tasks):
            task = "do_task_%d" % t  # the base sentence with underscores, as LIBERO-Plus names its tasks
            for v in range(per_task):
                lang_family = v == per_task - 1
                w.writerow([i, task, "language+view+initstate" if lang_family else "view+initstate",
                            "%s_v%d.bddl" % (task, v), 0 if lang_family else 1,
                            "do task %d" % t if lang_family else "do task %d view %d 1" % (t, v)])
                i += 1
    return i


def write_table(d, suite, n, cols):
    """Outcomes: instance i succeeds under column c when (i + offset_c) % 3 == 0."""
    with open(os.path.join(d, "eval_table_libero_plus_%s.csv" % suite), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["instance"] + cols)
        for i in range(n):
            w.writerow([i] + [1 if (i + k) % 3 == 0 else 0 for k, _ in enumerate(cols)])


@pytest.fixture()
def synthetic(tmp_path):
    cols = ["pi0", "pi0_cleanlang", "oft", "oft_cleanlang"]
    for suite in SUITES:
        n = write_labels(tmp_path, suite)
        write_table(tmp_path, suite, n, cols)
    return tmp_path


def test_paired_counts_rows(synthetic):
    out = synthetic / "out"
    r = subprocess.run([sys.executable, os.path.join(LP, "analysis", "paired_counts.py"), "--tables-dir", str(synthetic),
                        "--labels-dir", str(synthetic), "--out-dir", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(open(out / "paired_counts.csv")))
    assert len(rows) == 8  # two configurations with both arms, four suites
    got = {(x["policy"], x["suite"]): x for x in rows}
    # pi0: original column 0 succeeds at i % 3 == 0 (67 of 200), repaired column 1 at (i+1) % 3 == 0
    # (66 of 200); every success is discordant, so gained = 66 and lost = 67
    x = got[("pi0", "libero_object")]
    assert (int(x["n"]), int(x["shipped_successes"]), int(x["repaired_successes"])) == (200, 67, 66)
    assert int(x["gained"]) == 66 and int(x["lost"]) == 67
    assert abs(float(x["delta_pp"]) + 0.5) < 1e-9
    assert float(x["mcnemar_p"]) > 0.9
    # the control family is the ten language instances (19, 39, ..., 199); their paired delta is zero here
    assert int(x["control_n"]) == 10
    eff = json.loads((out / "instruction_effects.json").read_text())
    assert {e["policy"] for e in eff} == {"pi0", "oft"}
    assert (out / "instruction_matrix.txt").is_file()
    assert "matrix incomplete" in r.stdout  # eight of the ten configurations are absent


def test_mcnemar_exact():
    sys.path.insert(0, os.path.join(LP, "analysis"))
    from paired_counts import mcnemar
    assert abs(mcnemar(3, 0) - 0.25) < 1e-12  # 2 * (1/2)^3
    assert abs(mcnemar(0, 0) - 1.0) < 1e-12
    assert abs(mcnemar(5, 5) - 1.0) < 1e-12
    # symmetric in the two discordant counts and monotone in their imbalance
    assert abs(mcnemar(20, 5) - mcnemar(5, 20)) < 1e-12
    assert mcnemar(20, 5) < mcnemar(15, 10)


def test_pairedrng_setup_selects_100(synthetic):
    r = subprocess.run([sys.executable, os.path.join(LP, "pairedrng", "pairedrng_setup.py"), "--labels-dir", str(synthetic),
                        "--out-dir", str(synthetic / "ids")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for suite in SUITES:
        d = json.load(open(synthetic / "ids" / ("pairedrng_ids_%s.json" % suite)))
        assert len(d["ids"]) == 100 and len(set(d["ids"])) == 100
        # ten per base task at positions round(j * 20 / 10): the even variants of each task
        assert d["ids"][:10] == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


def test_repair_census_runs(synthetic):
    r = subprocess.run([sys.executable, os.path.join(LP, "fold", "repair_census.py"), "--labels-dir", str(synthetic)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "TOTAL affected: 0 of 800" in r.stdout
