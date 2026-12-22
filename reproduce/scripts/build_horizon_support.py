#!/usr/bin/env python3
"""Is the support gap a property of the weights, or of the weights under an execution protocol?

The support gap is measured at each policy's default horizon of 50 actions. The horizon diagnostic
shows that executing 10 actions instead moves standard LIBERO success by 12 to 16 points. This
script recomputes the same support field with the executed horizon set to 10, on the same tasks, the
same cells and the same 20 initial states, so the two differ in one factor.

The retained cells are held fixed at the mask the reference defined at the default horizon, and are
not recomputed at the new horizon: changing both the cells and the horizon would leave nothing
isolated. A mask recomputed at the new horizon is a separate sensitivity and is not this table.

Inputs:
  data/certification_with_xvla.json               the banked default-horizon fields and the mask
  source_snapshots/horizon10_rows.txt             the h=10 rows, concatenated from the campaign's
                                                  results_hz10*/rows_*.txt, format
                                                  `policy=<p> seed=<s> dx=<x> dy=<y> | success=<v>`
                                                  prefixed by `task=<n>` per source file
Writes tables/horizon_support.tex, tables/horizon_numbers.tex and data/horizon_support.json.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SRC = ROOT / "source_snapshots"
ROW = re.compile(r"task=(\d+)\s+policy=(\S+)\s+seed=(\d+)\s+dx=(\S+)\s+dy=(\S+)\s*\|\s*success=([\d.]+)")
NAME = {"pi05_libero_ckpt": "pi0.5", "pi0_official_ckpt": "pi0", "pi0_libero_ckpt": "pi0",
        "smolvla_official_ckpt": "SmolVLA", "smolvlap_official_ckpt": "SmolVLA+",
        "vjepa": "VLA-JEPA", "vlajepa_official_ckpt": "VLA-JEPA", "ckpts/xvla": "X-VLA"}
SEEDS = 3  # the banked default-horizon field is a three-seed mean; the contrast must match it
SHOW = {"pi0": r"$\pi_0$", "pi0.5": r"$\pi_{0.5}$", "SmolVLA": "SmolVLA",
        "SmolVLA+": "SmolVLA-LP", "X-VLA": "X-VLA"}
# Every policy the support field ranks. X-VLA joined the field after the other four, and its
# h=10 rows are measured on the same tasks, cells and seeds under the same fixed mask.
ORDER = ["pi0", "pi0.5", "SmolVLA", "SmolVLA+", "X-VLA"]
# The left block of the table is each policy's own shipped horizon, which is not 50 for all of them.
# Labelling the block "h=50" was right while the panel held four policies that all ship 50, and
# would be wrong for X-VLA, whose release executes 30.
DEFAULT_H = {"pi0": 50, "pi0.5": 50, "SmolVLA": 50, "SmolVLA+": 50, "X-VLA": 30}


def signed(value):
    """A signed number for running LaTeX text, with a real minus sign."""
    return ("$-$%.2f" if value < 0 else "$+$%.2f") % abs(value)


def cell_key(dx, dy):
    return (round(float(dx), 4), round(float(dy), 4))


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--exclude-task", type=int, action="append", default=[],
                help="a task to leave out of the field, named in the output and in the macro the "
                     "caption prints. Use only when the task cannot be measured at this horizon, "
                     "and say so in the text; the default is that every task must be present.")
args = ap.parse_args()
EXCLUDED = sorted(set(args.exclude_task))

# The merged record, which is the banked one with X-VLA's field folded in under the same
# reference mask. For the four policies the banked record already held it is byte-identical,
# so reading it here changes nothing until X-VLA joins ORDER.
cert = json.loads((ROOT / "data" / "certification_with_xvla.json").read_text())
# mask: the cells the reference retained for each policy and task, at the default horizon
mask = {}
for task, rec in cert["tasks"].items():
    # the reference mask is one set of cells per task, shared by every candidate
    m = rec["variants"]["vlajepa_witness"]["mask"]
    keep = {cell_key(c["dx"], c["dy"]) for c in m["cell_decisions"] if c.get("certified")}
    for pol in ORDER:
        mask[(int(task), pol)] = keep

# One value per (task, policy, seed, cell): a row banked twice by two passes of the sweep is the
# same evaluation, and the campaign's convention is to keep the first record rather than to average
# duplicates, which would weight one seed twice.
seen, rows = {}, defaultdict(list)
for line in (SRC / "horizon10_rows.txt").read_text().splitlines():
    m = ROW.search(line)
    if not m:
        continue
    task, pol, seed, dx, dy, val = m.groups()
    name = NAME.get(pol, pol)
    key = (int(task), name, int(seed), cell_key(dx, dy))
    if key in seen:
        continue
    seen[key] = float(val)
    rows[(int(task), name, cell_key(dx, dy))].append(float(val))
print("unique (task, policy, seed, cell) records: %d" % len(seen))

out, missing = {}, []
for pol in ORDER:
    per_task = {}
    for task in range(10):
        if task in EXCLUDED:
            continue
        keep = mask.get((task, pol))
        if not keep:
            missing.append((task, pol, "no mask"))
            continue
        point = rows.get((task, pol, (0.0, 0.0)))
        field = [(c, rows.get((task, pol, c))) for c in sorted(keep) if c != (0.0, 0.0)]
        if not point or any(v is None for _, v in field) or not field:
            missing.append((task, pol, "cells not yet run"))
            continue
        # Every cell must carry all three evaluation seeds. The banked h=50 field is a three-seed
        # mean, and a two-seed mean at h=10 is not the same measurement: the change would then mix
        # the effect of the horizon with the effect of dropping a seed. An earlier version checked
        # only that each cell existed, and wrote a table in which some cells had two seeds.
        short = [c for c, v in field if len(v) != SEEDS] + ([] if len(point) == SEEDS else [(0.0, 0.0)])
        if short:
            missing.append((task, pol, "%d of %d cells short of %d seeds"
                            % (len(short), len(field) + 1, SEEDS)))
            continue
        b = sum(point) / len(point)
        f = sum(sum(v) / len(v) for _, v in field) / len(field)
        # Six places, not four: the tables round again to one decimal of a percent, and a value stored
        # at four places can round twice across a half (X-VLA h=10 F: 0.22147 -> 0.2215 -> 22.2 where
        # the records give 22.1; found 2026-09-25).
        per_task[task] = {"bench": round(b, 6), "field": round(f, 6), "gap": round(b - f, 6),
                          "cells": len(field), "seeds": len(point)}
    if per_task:
        out[pol] = per_task

if missing:
    # A partial field is not a smaller version of this table, it is a different one: the policies
    # would be averaged over different task sets and the gap change would not be comparable across
    # rows. Writing it would put a number in the manuscript that no later run reproduces.
    raise SystemExit(
        "INCOMPLETE: %d of %d policy-task cells are not ready, e.g. %s. "
        "No table is written until the field is complete."
        % (len(missing), len(ORDER) * (10 - len(EXCLUDED)), missing[:4]))

lines, macros = [], []
for pol in ORDER:
    if pol not in out:
        continue
    pt = out[pol]
    b50 = sum(cert["tasks"][str(t)]["policies"][pol]["bench"]["mean"] for t in pt) / len(pt)
    f50 = sum(cert["tasks"][str(t)]["policies"][pol]["certified_fields"]["vlajepa_witness"]["mean"] for t in pt) / len(pt)
    b10 = sum(v["bench"] for v in pt.values()) / len(pt)
    f10 = sum(v["field"] for v in pt.values()) / len(pt)
    lines.append(" & ".join([SHOW[pol], str(DEFAULT_H[pol]), "%.3f" % b50, "%.3f" % f50, "%.3f" % (b50 - f50),
                             "%.3f" % b10, "%.3f" % f10, "%.3f" % (b10 - f10),
                             "%+.3f" % ((b10 - f10) - (b50 - f50))]) + r" \\")
    out[pol]["summary"] = {"tasks": len(pt), "bench50": round(b50, 6), "field50": round(f50, 6),
                           "gap50": round(b50 - f50, 6), "bench10": round(b10, 6),
                           "field10": round(f10, 6), "gap10": round(b10 - f10, 6),
                           "gap_change": round((b10 - f10) - (b50 - f50), 6)}
    # len(pt) would count the summary key just added to it, which is how an earlier run reported
    # eleven tasks for a ten-task panel.
    print("%-9s tasks=%2d  gap %.3f -> %.3f  (change %+.3f)"
          % (pol, out[pol]["summary"]["tasks"], b50 - f50, b10 - f10, (b10 - f10) - (b50 - f50)))

if lines:
    (ROOT / "tables" / "horizon_support.tex").write_text(
        "% Generated by scripts/build_horizon_support.py. Cells held fixed at the default-horizon mask.\n"
        r"\begin{tabular}{lccccccccc}" "\n" r"\toprule" "\n"
        r"& & \multicolumn{3}{c}{default $h$} & \multicolumn{3}{c}{$h=10$} & \\" "\n"
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n"
        r"Policy & $h$ & $B$ & $\Fref$ & Gap & $B$ & $\Fref$ & Gap & $\Delta$ gap \\" "\n"
        r"\midrule" "\n" + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    gaps = [out[p]["summary"] for p in out if "summary" in out[p]]
    macros = [r"\newcommand{\GapFiftyMin}{%.2f}" % min(g["gap50"] for g in gaps),
              r"\newcommand{\GapFiftyMax}{%.2f}" % max(g["gap50"] for g in gaps),
              r"\newcommand{\GapTenMin}{%.2f}" % min(g["gap10"] for g in gaps),
              r"\newcommand{\GapTenMax}{%.2f}" % max(g["gap10"] for g in gaps),
              # A signed number printed into running text needs a math minus, not the hyphen
              # "%+.2f" produces, which sets shorter than every other minus on the page.
              r"\newcommand{\GapChangeMin}{%s}" % signed(min(g["gap_change"] for g in gaps)),
              r"\newcommand{\GapChangeMax}{%s}" % signed(max(g["gap_change"] for g in gaps)),
              r"\newcommand{\GapTasks}{%d}" % max(g["tasks"] for g in gaps),
              r"\newcommand{\GapPolicies}{%d}" % len(gaps)]
    macros.append(r"\newcommand{\GapTasksExcluded}{%s}"
                  % (", ".join(str(t) for t in EXCLUDED) if EXCLUDED else ""))
    (ROOT / "tables" / "horizon_numbers.tex").write_text(
        "% Generated by scripts/build_horizon_support.py"
        + (" with tasks %s excluded.\n" % ", ".join(str(t) for t in EXCLUDED) if EXCLUDED else ".\n")
        + "\n".join(macros) + "\n")
out["excluded_tasks"] = EXCLUDED
(ROOT / "data" / "horizon_support.json").write_text(json.dumps(out, indent=1) + "\n")
print("wrote tables/horizon_support.tex for %d policies" % len([k for k in out if k in ORDER]))
