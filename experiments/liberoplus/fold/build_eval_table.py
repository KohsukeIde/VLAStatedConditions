"""Assemble every finished evaluation chunk into one outcome table per suite.

    python3 build_eval_table.py --eval-root $WORK_ROOT/results/eval --out-dir $WORK_ROOT/results

Layout read: <eval-root>/<env>/<suite>/<policy>/<condition>/chunk_<a>_<b>/eval_info.json, written
by LeRobot's evaluator. One row per instance, one column per (policy, condition), values 0/1 or
empty when that cell has not run. The instruction-confound and leaderboard analyses read this table
unchanged; they key on column names of the form <policy> and <policy>_cleanlang, so the repaired
condition is emitted under that suffix. Only the `shipped` and `repaired` condition directories are
folded; any other directory under a policy is left alone. Writes eval_table_<env>_<suite>.csv.
"""
import argparse
import csv
import glob
import json
import os
import pathlib


def read_chunk(path):
    """instance -> 0/1 from one eval_info.json; LeRobot stores per-episode rows with task index."""
    try:
        info = json.load(open(path))
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    eps = info.get("per_task") or []
    for e in eps:
        # LeRobot writes one record per task with the per-episode success list under metrics.
        successes = (e.get("metrics") or {}).get("successes") or []
        i = int(e.get("task_id", -1))
        if i >= 0 and successes:
            out[i] = 1 if successes[0] else 0
    return out


def build(root, env, out_dir):
    root, out_dir = pathlib.Path(root), pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for suite_dir in sorted((root / env).glob("libero_*")):
        suite = suite_dir.name
        table = {}
        cols = []
        for policy_dir in sorted(p for p in suite_dir.iterdir() if p.is_dir()):
            for cond_dir in sorted(p for p in policy_dir.iterdir() if p.is_dir()):
                if cond_dir.name not in ("shipped", "repaired"):
                    continue
                col = policy_dir.name + ("" if cond_dir.name == "shipped" else "_cleanlang")
                got = {}
                for chunk in glob.glob(str(cond_dir / "chunk_*" / "eval_info.json")):
                    got.update(read_chunk(chunk))
                if not got:
                    continue
                cols.append(col)
                for i, v in got.items():
                    table.setdefault(i, {})[col] = v
        if not table:
            continue
        ids = sorted(table)
        path = out_dir / ("eval_table_%s_%s.csv" % (env, suite))
        with open(path, "w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=["instance"] + cols)
            w.writeheader()
            for i in ids:
                w.writerow({"instance": i, **{c: table[i].get(c, "") for c in cols}})
        cover = {c: sum(1 for i in ids if table[i].get(c) in (0, 1)) for c in cols}
        print("%-16s %5d instances | %s" % (suite, len(ids), ", ".join("%s=%d" % kv for kv in cover.items())))
        written.append(path)
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    work = os.environ.get("WORK_ROOT")
    ap.add_argument("--eval-root", default=os.path.join(work, "results", "eval") if work else None,
                    required=not work, help="directory holding <env>/<suite>/... (default: $WORK_ROOT/results/eval)")
    ap.add_argument("--env", default="libero_plus", help="environment subdirectory (default libero_plus)")
    ap.add_argument("--out-dir", default=os.path.join(work, "results") if work else None,
                    required=not work, help="where the tables go (default: $WORK_ROOT/results)")
    a = ap.parse_args()
    if not build(a.eval_root, a.env, a.out_dir):
        raise SystemExit("no finished chunk under %s/%s" % (a.eval_root, a.env))


if __name__ == "__main__":
    main()
