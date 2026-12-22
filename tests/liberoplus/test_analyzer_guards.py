"""Positive controls for the input guards in experiments/liberoplus/pairedrng/pairedrng_analyze.py.

Each case is a defect the analysis must refuse: the guards must stop the run. Synthetic cells and a
synthetic 100-instance roster per suite; no real output is touched.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ANALYZE = os.path.join(REPO_ROOT, "experiments", "liberoplus", "pairedrng", "pairedrng_analyze.py")

SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
POLICIES = ["pi0", "pi05", "smolvla", "smolvla_plus"]
HSUF = ["", "_h10"]
REPS = [1, 2, 3]
COND = ["shipped", "repaired"]


def build(tmp, mutate=None):
    """Write a complete synthetic 192-cell tree whose outcomes are all 0, then apply one mutation."""
    results = os.path.join(tmp, "results")
    os.makedirs(results, exist_ok=True)
    roster = {}
    for k, suite in enumerate(SUITES):
        ids = [7 * i + k for i in range(100)]
        roster[suite] = ids
        json.dump({"suite": suite, "ids": ids}, open(os.path.join(results, "pairedrng_ids_%s.json" % suite), "w"))
    for suite in SUITES:
        for policy in POLICIES:
            for hsuf in HSUF:
                for rep in REPS:
                    for cond in COND:
                        d = os.path.join(results, "eval", "pairedrng", suite,
                                         "%s%s_r%d" % (policy, hsuf, rep), cond, "chunk_sel100")
                        os.makedirs(d)
                        per = [{"task_id": i, "metrics": {"successes": [False]}} for i in roster[suite]]
                        json.dump({"per_task": per}, open(os.path.join(d, "eval_info.json"), "w"))
    if mutate:
        mutate(tmp, roster)


def cell(tmp, suite="libero_object", policy="pi0", hsuf="", rep=1, cond="shipped"):
    return os.path.join(tmp, "results", "eval", "pairedrng", suite, "%s%s_r%d" % (policy, hsuf, rep),
                        cond, "chunk_sel100", "eval_info.json")


def drop_one(tmp, roster):
    p = cell(tmp); d = json.load(open(p)); d["per_task"] = d["per_task"][:-1]; json.dump(d, open(p, "w"))


def string_outcome(tmp, roster):
    p = cell(tmp); d = json.load(open(p)); d["per_task"][0]["metrics"]["successes"] = ["False"]; json.dump(d, open(p, "w"))


def duplicate_id(tmp, roster):
    p = cell(tmp); d = json.load(open(p)); d["per_task"].append(dict(d["per_task"][0])); json.dump(d, open(p, "w"))


def foreign_id(tmp, roster):
    p = cell(tmp); d = json.load(open(p)); d["per_task"][0]["task_id"] = 999999; json.dump(d, open(p, "w"))


def missing_cell(tmp, roster):
    os.remove(cell(tmp, policy="smolvla", hsuf="_h10", rep=3, cond="repaired"))


CASES = [("one instance removed", drop_one), ('outcome recorded as the string "False"', string_outcome),
         ("instance recorded twice", duplicate_id), ("instance outside the roster", foreign_id),
         ("one of the 192 cells absent", missing_cell), ("unmutated control", None)]


def run(tmp):
    results = os.path.join(tmp, "results")
    return subprocess.run([sys.executable, ANALYZE, "--results", results, "--ids-dir", results,
                           "--out", os.path.join(results, "pairedrng_analysis.md")],
                          capture_output=True, text=True)


@pytest.mark.parametrize("name,mutate", CASES)
def test_guard(name, mutate):
    tmp = tempfile.mkdtemp(prefix="prguard_")
    try:
        build(tmp, mutate)
        r = run(tmp)
        stopped = r.returncode != 0
        want_stop = mutate is not None
        assert stopped == want_stop, (r.stdout, r.stderr)
        if mutate is None:
            assert os.path.isfile(os.path.join(tmp, "results", "pairedrng_analysis.md"))
            assert "## 2. Pooled over replicates" in r.stdout
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    fails = 0
    for name, mutate in CASES:
        tmp = tempfile.mkdtemp(prefix="prguard_")
        try:
            build(tmp, mutate)
            r = run(tmp)
            stopped = r.returncode != 0
            want_stop = mutate is not None
            ok = stopped == want_stop
            fails += (not ok)
            msg = (r.stderr.strip().splitlines() or [""])[-1][:110]
            print("%-42s exit %-3d %s   %s" % (name, r.returncode, "PASS" if ok else "FAIL", msg if stopped else ""))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print("guards failing:", fails)
    sys.exit(1 if fails else 0)
