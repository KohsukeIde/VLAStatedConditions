#!/usr/bin/env python3
"""Instruction effect by perturbation family, and the four appendix tables built from it.

For each suite, each configuration column and each family label of source_snapshots/labels_<suite>.csv
(plus ALL): the paired n (instances where the column has an outcome under both instructions), the
original and repaired success rates and their difference in points. This is the audit root's
scratch/instruction_by_factor.py (which wrote results/instruction_by_factor.json and .md, copied
here as source_snapshots/instruction_by_factor.{json,md}), moved into the paper repository so the
record can be rebuilt from the per-instance snapshots after a correction to them. Two details are
fixed rather than left as they were:
  * the audit root ordered families by size and broke ties by Python set order, which depends on the
    process's hash seed; the order of its record is kept here as a constant (FACTOR_ORDER);
  * the four tables tables/instruction_by_factor_<suite>.tex were written from the record by a
    one-off step with no generator in either repository. main() writes them, and on the
    pre-correction snapshot reproduces them byte for byte below the header line. Their pooled
    'intensity levels 1--5' row is, as in those tables, the n-weighted mean of the five one-decimal
    per-level effects, not the effect recomputed from pooled counts.

Input: source_snapshots/eval_table_libero_plus_<suite>.csv and source_snapshots/labels_<suite>.csv
(`--object-csv` substitutes another Object table, e.g. an earlier revision, for verification).
Writes source_snapshots/instruction_by_factor.json, source_snapshots/instruction_by_factor.md and
tables/instruction_by_factor_<suite>.tex, or the same names under `--out-dir`.
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
COLS = ["pi0", "pi05", "smolvla", "smolvla_plus", "vlajepa", "molmoact2", "evo1", "xvla", "oft", "oftplus_sii",
        "pi0_h10", "pi05_h10", "smolvla_h10", "smolvla_plus_h10"]
TABLE_COLS = COLS[:10]
LEVELS = ["level1", "level2", "level3", "level4", "level5"]
FACTOR_ORDER = {
    "libero_object": ["view+initstate", "view+initstate+noise", "language+view+initstate", "light", "add",
                      "table", "tb", "level5", "level1", "level4", "level2", "level3"],
    "libero_spatial": ["view+initstate", "language+view+initstate", "view+initstate+noise", "light", "add",
                       "table", "tb", "level3", "level2", "level4", "level5", "level1"],
    "libero_goal": ["view+initstate", "language+view+initstate", "view+initstate+noise", "light", "add",
                    "table", "tb", "level3", "level5", "level4", "level2", "level1"],
    "libero_10": ["view+initstate", "view+initstate+noise", "language+view+initstate", "light", "add",
                  "table", "tb", "level4", "level3", "level5", "level2", "level1"],
}
TABLE_ROWS = [("view+initstate", "camera + initial state"), ("view+initstate+noise", "camera + state + noise"),
              ("light", "lighting"), ("add", "added objects"), ("table", "table"), ("tb", "table + background"),
              (tuple(LEVELS), "intensity levels 1--5"), ("language+view+initstate", "rewritten language (control)")]
TABLE_HEAD = (r"Family & $n$ & $\pi_0$ & $\pi_{0.5}$ & SmolVLA & SmolVLA-LP & VLA-JEPA & MolmoAct2 & EVO-1 & "
              r"X-VLA & OFT & OFT-LP \\")


def record(suite, object_csv=None):
    path = Path(object_csv) if (suite == "libero_object" and object_csv) else \
        ROOT / "source_snapshots" / ("eval_table_libero_plus_%s.csv" % suite)
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    with (ROOT / "source_snapshots" / ("labels_%s.csv" % suite)).open() as fh:
        lab = {int(r["instance"]): r["factor"] for r in csv.DictReader(fh)}
    order = FACTOR_ORDER[suite]
    size = {f: sum(1 for v in lab.values() if v == f) for f in order}
    if set(lab.values()) != set(order) or any(size[a] < size[b] for a, b in zip(order, order[1:])):
        raise SystemExit("%s: the family labels no longer match the recorded order" % suite)
    out, md = {}, ["## %s" % suite, "", "| factor | n | " + " | ".join(COLS) + " |", "|---|---|" + "---|" * len(COLS)]
    for f in order + ["ALL"]:
        ids = {int(r["instance"]) for r in rows if f == "ALL" or lab.get(int(r["instance"])) == f}
        line, rec = [], {}
        for c in COLS:
            both = [r for r in rows if int(r["instance"]) in ids
                    and r.get(c) in ("0", "1") and r.get(c + "_cleanlang") in ("0", "1")]
            if not both:
                line.append("-")
                continue
            n = len(both)
            b = sum(int(r[c]) for r in both)
            a = sum(int(r[c + "_cleanlang"]) for r in both)
            d = 100.0 * (a - b) / n
            rec[c] = {"n": n, "shipped_pct": round(100.0 * b / n, 1), "repaired_pct": round(100.0 * a / n, 1),
                      "delta_pp": round(d, 1)}
            line.append("%+.1f" % d)
        out[f] = {"n_instances": len(ids), "cells": rec}
        md.append("| %s | %d | %s |" % (f, len(ids), " | ".join(line)))
    md.append("")
    return out, md


def cell(v):
    return "0.0" if v == 0 else ("$+$%.1f" % v if v > 0 else "$-$%.1f" % -v)


def table(rec):
    lines = ["% Generated by scripts/build_instruction_by_factor.py from source_snapshots/instruction_by_factor.json.",
             r"\begin{tabular}{lrrrrrrrrrrr}", r"\toprule", TABLE_HEAD, r"\midrule"]
    for key, label in TABLE_ROWS + [("ALL", "all instances")]:
        if key == "ALL":
            lines.append(r"\midrule")
        if isinstance(key, tuple):
            n = sum(rec[f]["n_instances"] for f in key)
            vals = [sum(rec[f]["cells"][c]["delta_pp"] * rec[f]["cells"][c]["n"] for f in key)
                    / sum(rec[f]["cells"][c]["n"] for f in key) for c in TABLE_COLS]
        else:
            n = rec[key]["n_instances"]
            vals = [rec[key]["cells"][c]["delta_pp"] for c in TABLE_COLS]
        lines.append("%s & %d & %s \\\\" % (label, n, " & ".join(cell(v) for v in vals)))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-csv", help="substitute Object per-instance table (verification)")
    ap.add_argument("--out-dir", help="write source_snapshots/ and tables/ under this directory instead")
    args = ap.parse_args()
    base = Path(args.out_dir) if args.out_dir else ROOT
    (base / "source_snapshots").mkdir(parents=True, exist_ok=True)
    (base / "tables").mkdir(parents=True, exist_ok=True)
    out = {}
    md = ["# Instruction effect by perturbation family (points, repaired minus shipped)", ""]
    for suite in SUITES:
        out[suite], lines = record(suite, args.object_csv)
        md += lines
        (base / "tables" / ("instruction_by_factor_%s.tex" % suite)).write_text(table(out[suite]))
    with (base / "source_snapshots" / "instruction_by_factor.json").open("w") as fh:
        json.dump(out, fh, indent=1)
    (base / "source_snapshots" / "instruction_by_factor.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
