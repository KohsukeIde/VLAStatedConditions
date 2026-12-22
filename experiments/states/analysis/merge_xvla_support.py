#!/usr/bin/env python3
"""Fold the X-VLA support field into the banked certification record.

The support panel was measured for four ranked policies against the VLA-JEPA reference. X-VLA is the
one further policy the shift-applying evaluation process can construct, so its field is measured on
the same ten tasks, the same six cells and the same three seeds, and folded here into the same
record the paper reads.

The reference mask is NOT recomputed. It is the set of cells VLA-JEPA reaches on a task, fixed when
the field was banked, and every ranked policy is scored on that same set. Recomputing it for a new
policy would score each policy on its own cells and make the rows incomparable.

Inputs:
  --certification   the banked record (four ranked policies, the reference, and the per-task masks),
                    multitask_certification.json
  --rows            the X-VLA rows, one line per evaluation, each prefixed `task=<n>`
Row format: `task=<n> policy=<path> seed=<s> dx=<x> dy=<y> | success=<v> | exit=<c>`

The merged record goes to --out. Refuses to write a record in which any task is missing a cell, for
the reason the horizon table refuses one: a field averaged over a different set of cells per policy
is a different measurement, not a partial one. With --off-support, the same numbers are also written
in the row shape the figures read (rows for other policies are left as they are).
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROW = re.compile(r"task=(\d+)\s+policy=(\S+)\s+seed=(\d+)\s+dx=(\S+)\s+dy=(\S+)\s*\|\s*success=([\d.]+)")
NAME = "X-VLA"
SEEDS = (0, 1, 2)


def cell(dx, dy):
    return (round(float(dx), 4), round(float(dy), 4))


def load_rows(path):
    """One value per (task, seed, cell). A row banked twice by two passes of the sweep is the same
    evaluation, and the campaign keeps the first record rather than averaging, which would weight
    one seed twice."""
    seen, out = set(), {}
    for line in Path(path).read_text().splitlines():
        m = ROW.search(line)
        if not m or "xvla" not in m.group(2):
            continue
        task, seed, dx, dy, val = int(m.group(1)), int(m.group(3)), m.group(4), m.group(5), float(m.group(6))
        key = (task, seed, cell(dx, dy))
        if key in seen:
            continue
        seen.add(key)
        out[key] = val
    return out


def merge(cert, rows):
    """Add the X-VLA field to every task of the record; return the per-task summary."""
    missing, summary = [], {}
    for task_s, rec in sorted(cert["tasks"].items(), key=lambda kv: int(kv[0])):
        task = int(task_s)
        mask = rec["variants"]["vlajepa_witness"]["mask"]["cell_decisions"]
        keep = {cell(c["dx"], c["dy"]) for c in mask if c.get("certified")}
        probe = {cell(c["dx"], c["dy"]) for c in mask}
        bench, field, stress = [], [], []
        for seed in SEEDS:
            b = rows.get((task, seed, (0.0, 0.0)))
            if b is None:
                missing.append((task, seed, "benchmark point"))
                continue
            bench.append(b)
            # The mask lists the five off-support probe cells and never the standard state, so
            # these are the retained cells and all probe cells, with no origin to exclude.
            ks = [rows.get((task, seed, c)) for c in sorted(keep)]
            ps = [rows.get((task, seed, c)) for c in sorted(probe)]
            if any(v is None for v in ks) or any(v is None for v in ps) or not ks:
                missing.append((task, seed, "off-support cells"))
                continue
            field.append(sum(ks) / len(ks))
            stress.append(sum(ps) / len(ps))
        if len(bench) == len(SEEDS) and len(field) == len(SEEDS):
            summary[task] = dict(bench=sum(bench) / 3, field=sum(field) / 3,
                                 stress=sum(stress) / 3, cells=len(keep),
                                 bench_sd=statistics.stdev(bench), field_sd=statistics.stdev(field))
            rec["policies"][NAME] = {
                "bench": {"cells": 1, "mean": round(summary[task]["bench"], 6),
                          "per_seed": bench},
                "stress_field": {"mean": round(summary[task]["stress"], 6)},
                "certified_fields": {"vlajepa_witness": {
                    "mean": round(summary[task]["field"], 6),
                    "cells": summary[task]["cells"]}},
            }

    if missing:
        raise SystemExit("INCOMPLETE: %d task-seed entries are not ready, e.g. %s. No record is "
                         "written until every task has all three seeds on every cell."
                         % (len(missing), missing[:4]))
    return summary


def off_support_rows(summary):
    """The X-VLA rows in the shape of the per-task off-support record."""
    rows = []
    for task, s in sorted(summary.items()):
        rows.append({"task": task, "policy": NAME,
                     "bench": round(s["bench"], 6), "bench_sd": round(s["bench_sd"], 6),
                     "field": round(s["field"], 6), "field_sd": round(s["field_sd"], 6),
                     "cells": s["cells"], "stress": round(s["stress"], 6),
                     "source": "support panel extension; cells fixed at the reference mask"})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--certification", type=Path, required=True, help="banked multitask_certification.json")
    ap.add_argument("--rows", type=Path, required=True, help="task-prefixed X-VLA rows")
    ap.add_argument("--out", type=Path, required=True, help="merged record to write")
    ap.add_argument("--off-support", type=Path, default=None,
                    help="per-task off-support row file to update in place (created if absent)")
    args = ap.parse_args(argv)

    cert = json.loads(args.certification.read_text())
    rows = load_rows(args.rows)
    print("unique (task, seed, cell) X-VLA records: %d" % len(rows))
    summary = merge(cert, rows)

    for task in sorted(summary):
        s = summary[task]
        print("task %d  bench %.3f  reference-selected %.3f  all-translated %.3f  gap %.3f  (%d cells)"
              % (task, s["bench"], s["field"], s["stress"], s["bench"] - s["field"], s["cells"]))
    mb = sum(s["bench"] for s in summary.values()) / len(summary)
    mf = sum(s["field"] for s in summary.values()) / len(summary)
    print("mean over %d tasks: bench %.3f, reference-selected %.3f, gap %.3f" % (len(summary), mb, mf, mb - mf))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cert, indent=1) + "\n")
    print("wrote %s" % args.out)

    if args.off_support is not None:
        off = json.loads(args.off_support.read_text()) if args.off_support.is_file() else []
        off = [r for r in off if r["policy"] != NAME] + off_support_rows(summary)
        off.sort(key=lambda r: (r["task"], r["policy"]))
        args.off_support.parent.mkdir(parents=True, exist_ok=True)
        args.off_support.write_text(json.dumps(off, indent=1) + "\n")
        print("wrote %s with %d rows (%d for %s)" % (args.off_support, len(off), len(summary), NAME))
    return 0


if __name__ == "__main__":
    sys.exit(main())
