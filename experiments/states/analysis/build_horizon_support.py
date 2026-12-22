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
  --certification   the default-horizon certification record with the mask (certification_with_xvla.json)
  --rows            the h=10 rows, one line per evaluation in the format
                    `task=<n> policy=<p> seed=<s> dx=<x> dy=<y> | success=<v>`
Writes the per-policy record (--out-json) and, with --out-tex-dir, the table and macro fragments.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROW = re.compile(r"task=(\d+)\s+policy=(\S+)\s+seed=(\d+)\s+dx=(\S+)\s+dy=(\S+)\s*\|\s*success=([\d.]+)")
NAME = {"pi05_libero_ckpt": "pi0.5", "pi05": "pi0.5", "pi0_official_ckpt": "pi0", "pi0_libero_ckpt": "pi0",
        "smolvla_official_ckpt": "SmolVLA", "smolvlap_official_ckpt": "SmolVLA+",
        "vjepa": "VLA-JEPA", "vlajepa_official_ckpt": "VLA-JEPA", "ckpts/xvla": "X-VLA"}
SEEDS = 3  # the banked default-horizon field is a three-seed mean; the contrast must match it
SHOW = {"pi0": r"$\pi_0$", "pi0.5": r"$\pi_{0.5}$", "SmolVLA": "SmolVLA",
        "SmolVLA+": "SmolVLA+", "X-VLA": "X-VLA"}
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


def reference_mask(cert):
    """The cells the reference retained for each policy and task, at the default horizon."""
    mask = {}
    for task, rec in cert["tasks"].items():
        # the reference mask is one set of cells per task, shared by every candidate
        m = rec["variants"]["vlajepa_witness"]["mask"]
        keep = {cell_key(c["dx"], c["dy"]) for c in m["cell_decisions"] if c.get("certified")}
        for pol in ORDER:
            mask[(int(task), pol)] = keep
    return mask


def load_rows(path):
    """One value per (task, policy, seed, cell): a row banked twice by two passes of the sweep is the
    same evaluation, and the campaign's convention is to keep the first record rather than to average
    duplicates, which would weight one seed twice."""
    seen, rows = {}, defaultdict(list)
    for line in Path(path).read_text().splitlines():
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
    return rows


def per_task_fields(cert, rows, excluded):
    mask = reference_mask(cert)
    out, missing = {}, []
    for pol in ORDER:
        per_task = {}
        for task in range(10):
            if task in excluded:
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
            # the records give 22.1).
            per_task[task] = {"bench": round(b, 6), "field": round(f, 6), "gap": round(b - f, 6),
                              "cells": len(field), "seeds": len(point)}
        if per_task:
            out[pol] = per_task
    return out, missing


def summarize(cert, out):
    """Per-policy summaries over the tasks, and the table rows they print as."""
    lines = []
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
    return lines


def write_tex(out, lines, excluded, tex_dir):
    tex_dir = Path(tex_dir)
    tex_dir.mkdir(parents=True, exist_ok=True)
    (tex_dir / "horizon_support.tex").write_text(
        "% Generated by build_horizon_support.py. Cells held fixed at the default-horizon mask.\n"
        r"\begin{tabular}{lccccccccc}" "\n" r"\toprule" "\n"
        r"& & \multicolumn{3}{c}{default $h$} & \multicolumn{3}{c}{$h=10$} & \\" "\n"
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n"
        r"Policy & $h$ & $B$ & $\Fref$ & Gap & $B$ & $\Fref$ & Gap & $\Delta$ gap \\" "\n"
        r"\midrule" "\n" + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    gaps = [out[p]["summary"] for p in out if p in ORDER and "summary" in out[p]]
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
                  % (", ".join(str(t) for t in excluded) if excluded else ""))
    (tex_dir / "horizon_numbers.tex").write_text(
        "% Generated by build_horizon_support.py"
        + (" with tasks %s excluded.\n" % ", ".join(str(t) for t in excluded) if excluded else ".\n")
        + "\n".join(macros) + "\n")


def build(cert, rows_path, excluded=()):
    excluded = sorted(set(excluded))
    rows = load_rows(rows_path)
    out, missing = per_task_fields(cert, rows, excluded)
    if missing:
        # A partial field is not a smaller version of this table, it is a different one: the policies
        # would be averaged over different task sets and the gap change would not be comparable across
        # rows. Writing it would put a number in the manuscript that no later run reproduces.
        raise SystemExit(
            "INCOMPLETE: %d of %d policy-task cells are not ready, e.g. %s. "
            "No table is written until the field is complete."
            % (len(missing), len(ORDER) * (10 - len(excluded)), missing[:4]))
    lines = summarize(cert, out)
    out["excluded_tasks"] = excluded
    return out, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, required=True, help="task-prefixed h=10 rows")
    ap.add_argument("--certification", type=Path, required=True,
                    help="default-horizon certification record with the reference mask")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-tex-dir", type=Path, default=None,
                    help="also write horizon_support.tex and horizon_numbers.tex here")
    ap.add_argument("--exclude-task", type=int, action="append", default=[],
                    help="a task to leave out of the field, named in the output and in the macro the "
                         "caption prints. Use only when the task cannot be measured at this horizon, "
                         "and say so in the text; the default is that every task must be present.")
    args = ap.parse_args(argv)
    cert = json.loads(args.certification.read_text())
    out, lines = build(cert, args.rows, args.exclude_task)
    if args.out_tex_dir is not None and lines:
        write_tex(out, lines, out["excluded_tasks"], args.out_tex_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote %s for %d policies" % (args.out_json, len([k for k in out if k in ORDER])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
