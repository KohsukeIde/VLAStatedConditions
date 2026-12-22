"""Select the fixed 100-instance subset per suite for the seeded replication and the padded control.

    python3 pairedrng_setup.py --labels-dir $WORK_ROOT/results [--out-dir DIR]

Reads labels_<suite>.csv (fold/label_suite.py) and writes pairedrng_ids_<suite>.json to --out-dir
(default: the labels directory; the launchers and analyses read it as PAIREDRNG_IDS_DIR). The rule:
per base-task group of the labels, k = round(100 / groups) instances at positions round(j * n / k)
of the group's sorted instance list, deduplicated; every suite must give exactly 100.

The per-instance seeding itself is eval/_instance_seed.py, imported by the evaluation entry points
and active when run_eval.sh receives LEROBOT_INSTANCE_SEED (the replicate seeds 101, 202, 303).
"""
import argparse
import csv
import json
import os

SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]


def select(labels_dir, out_dir):
    subset = {}
    for suite in SUITES:
        rows = list(csv.DictReader(open(os.path.join(labels_dir, "labels_%s.csv" % suite))))
        bytask = {}
        for r in rows:
            bytask.setdefault(r["task"], []).append(int(r["instance"]))
        ids = []
        k = round(100 / len(bytask))  # 10 per base task when the suite lists 10, 5 when it lists 20
        for task in sorted(bytask):
            inst = sorted(bytask[task]); n = len(inst)
            ids += [inst[min(n - 1, round(j * n / k))] for j in range(k)]
        ids = sorted(set(ids))
        assert len(ids) == 100, (suite, len(ids))
        subset[suite] = ids
        json.dump({"suite": suite, "rule": "per task group in labels (%d groups), positions round(j*n/k), k=%d" % (len(bytask), k), "ids": ids},
                  open(os.path.join(out_dir, "pairedrng_ids_%s.json" % suite), "w"))
    return subset


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    default_labels = os.path.join(os.environ["WORK_ROOT"], "results") if os.environ.get("WORK_ROOT") else None
    ap.add_argument("--labels-dir", default=default_labels, required=default_labels is None,
                    help="directory holding labels_<suite>.csv (default: $WORK_ROOT/results)")
    ap.add_argument("--out-dir", default=os.environ.get("PAIREDRNG_IDS_DIR"),
                    help="where pairedrng_ids_<suite>.json go (default: PAIREDRNG_IDS_DIR, else the labels directory)")
    a = ap.parse_args()
    out_dir = a.out_dir or a.labels_dir
    os.makedirs(out_dir, exist_ok=True)
    subset = select(a.labels_dir, out_dir)
    print("subset sizes:", {s: len(v) for s, v in subset.items()}, "->", out_dir)


if __name__ == "__main__":
    main()
