"""Perturbation family per instance for any LIBERO-Plus suite, from the encoded task name.

The fork encodes the perturbation in the task name; the same vocabulary is used in all four suites,
so one labeller serves them all. Also emits the base task (the unperturbed task the instance came
from) and whether the shipped instruction carries the encoding as text.

    LIBERO_PLUS_ROOT=... python3 label_suite.py libero_spatial [libero_goal ...] --out-dir $WORK_ROOT/results

Writes labels_<suite>.csv (columns: instance, task, factor, bddl, instruction_polluted, language)
into --out-dir (default $WORK_ROOT/results). Needs the LIBERO-Plus venv (setup/liberoplus_env) and
LIBERO_PLUS_ROOT; LIBERO_CONFIG_PATH defaults to <LIBERO_PLUS_ROOT>/.libero_config, which the setup
script writes.
"""
import argparse
import csv
import os
import re
import sys

SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
ENC = re.compile(r"\b(view|initstate|noise|level\d+|sample\d+|table|tb|light|add|language)\b")


def factor(name):
    n = name[:-5] if name.endswith(".bddl") else name
    lang = "_language_" in n
    view = "_view_" in n
    noise = "_noise_" in n
    if lang and view:
        return "language+view+initstate"
    if view and noise:
        return "view+initstate+noise"
    if view:
        return "view+initstate"
    m = re.search(r"_level(\d)_sample", n)
    if m:
        return "level%s" % m.group(1)
    for tag in ("_light_", "_table_", "_tb_", "_add_"):
        if tag in n:
            return tag.strip("_") if tag != "_light_" else "light"
    return "unperturbed"


def base_task(name):
    n = name[:-5] if name.endswith(".bddl") else name
    for marker in ("_view_", "_language_", "_level", "_light_", "_table_", "_tb_", "_add_"):
        if marker in n:
            n = n.split(marker)[0]
    return n


def label(suite, out_dir):
    from libero.libero import benchmark
    s = benchmark.get_benchmark_dict()[suite]()
    out = os.path.join(out_dir, "labels_%s.csv" % suite)
    with open(out, "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["instance", "task", "factor", "bddl", "instruction_polluted", "language"])
        counts = {}
        for i in range(s.n_tasks):
            t = s.get_task(i)
            f = factor(t.bddl_file)
            counts[f] = counts.get(f, 0) + 1
            w.writerow([i, base_task(t.bddl_file), f, t.bddl_file, int(bool(ENC.search(t.language))), t.language])
    print("%s: %d instances -> %s" % (suite, s.n_tasks, out))
    for f, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print("  %-26s %5d" % (f, n))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("suites", nargs="*", default=SUITES, help="suites to label (default: all four)")
    default_out = os.path.join(os.environ["WORK_ROOT"], "results") if os.environ.get("WORK_ROOT") else None
    ap.add_argument("--out-dir", default=default_out, required=default_out is None,
                    help="where labels_<suite>.csv go (default: $WORK_ROOT/results)")
    a = ap.parse_args()
    lp = os.environ.get("LIBERO_PLUS_ROOT")
    if not lp:
        raise SystemExit("set LIBERO_PLUS_ROOT to the LIBERO-Plus checkout (see setup/liberoplus_env)")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(lp, ".libero_config"))
    sys.path.insert(0, lp)
    os.makedirs(a.out_dir, exist_ok=True)
    for suite in a.suites:
        label(suite, a.out_dir)


if __name__ == "__main__":
    main()
