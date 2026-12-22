#!/usr/bin/env python3
"""Appendix table app_threshold: reference-selected
success at three recoverability thresholds (tau = 0.50, 0.75, 0.90) for the primary reference
(VLA-JEPA), one row per ranked candidate plus a summary row.

Reads the same records scripts/build_tau_table.py reads: source_snapshots/tau_sensitivity.json
(mask by threshold, per task, for the four candidates the file already carries) and
source_snapshots/multitask_certification.json (each candidate's standard-state success). That
script's own file (a top-level script, not import-safe) is not imported; its loading and X-VLA
reconstruction logic (source_snapshots/xvla_support_rows.txt, the same released support rows used
for the main X-VLA panel) is replicated here rather than re-derived, so the numbers are the same
numbers, not re-measured.

Values are averaged over the ten tasks, tasks equally weighted (no task's mask was undefined at any
of the three thresholds for any of the five candidates, checked below).

The same comparison at ten executed actions, and the alternative-reference check at both horizons,
are computed from the pinned episode records (data/pinned/C2_pinned_episodes.jsonl.gz at the default
horizon, C3 and BREADTH_h10 at h=10) with the loader of scripts/build_gap_change_intervals.py. The
default-horizon values from those records are checked against the snapshot values above before
anything is written. At h=10 the kept conditions stay those of VLA-JEPA at its default horizon, as
in Table 2; in the alternative-reference check each model acts as the reference at the horizon being
compared and is left out of its own comparison. Every pair whose standard score is not the higher of
the two must be a model succeeding in every episode on both sets, or the script refuses.

Writes tables/app_threshold.tex and tables/app_threshold_numbers.tex.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import apptbl_common as C
from build_gap_change_intervals import load, STANDARD, STATES, SEEDS

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SRC = ROOT / "source_snapshots"
ROW = re.compile(r"task=(\d+)\s+policy=(\S+)\s+seed=(\d+)\s+dx=(\S+)\s+dy=(\S+)\s*\|\s*success=([\d.]+)")


def _cell(dx, dy):
    return (round(float(dx), 4), round(float(dy), 4))


def xvla_cells():
    out = defaultdict(list)
    seen = set()
    for line in (SRC / "xvla_support_rows.txt").read_text().splitlines():
        m = ROW.search(line)
        if not m or "xvla" not in m.group(2):
            continue
        key = (int(m.group(1)), int(m.group(3)), _cell(m.group(4), m.group(5)))
        if key in seen:
            continue
        seen.add(key)
        out[(key[0], key[2])].append(float(m.group(6)))
    return out


def main():
    tau = json.loads((SRC / "tau_sensitivity.json").read_text())
    cert = json.loads((SRC / "multitask_certification.json").read_text())
    cands = [p for p in tau["policy_order"] if p != "VLA-JEPA"]  # pi0.5, SmolVLA, SmolVLA+, pi0
    xcells = xvla_cells()
    bench = {(t, p): cert["tasks"][t]["policies"][p]["bench"]["mean"]
             for t in cert["tasks"] for p in cert["tasks"][t]["policies"]}
    thresholds = sorted(tau["records"], key=float)
    if thresholds != ["0.50", "0.75", "0.90"]:
        raise SystemExit("expected thresholds 0.50/0.75/0.90, found %s" % thresholds)

    # standard[p] -> percent; field[p][tau] -> percent; pairs_over[tau] -> count of the 50 rows
    # where standard exceeds the reference-selected field.
    standard = {}
    field = {p: {} for p in cands + ["X-VLA"]}
    pairs_over = {k: 0 for k in thresholds}
    total_rows = {k: 0 for k in thresholds}
    # A task on which the reference keeps no condition at a threshold is undefined there and left
    # out of that threshold's averages and counts, never scored as zero.
    defined_tasks = {k: set() for k in thresholds}

    for p in cands:
        bs = [bench[(t, p)] for t in tau["records"][thresholds[0]]["tasks"]]
        standard[p] = sum(bs) / len(bs)
        for key in thresholds:
            rec = tau["records"][key]["tasks"]
            fs = []
            for t, tv in rec.items():
                cf = tv["variants"]["primary_witness"]["certified_fields"].get(p)
                if cf is None or not cf.get("defined"):
                    continue
                defined_tasks[key].add(t)
                fs.append(cf["mean"])
                pairs_over[key] += int(bench[(t, p)] > cf["mean"])
                total_rows[key] += 1
            field[p][key] = sum(fs) / len(fs)

    # X-VLA: reconstructed from the reference's per-cell mask against the released support rows,
    # the same technique scripts/build_tau_table.py uses for its own X-VLA row.
    xb = []
    for key in thresholds:
        rec = tau["records"][key]["tasks"]
        bs, fs = [], []
        for t, tv in rec.items():
            per = {_cell(c["dx"], c["dy"]): c["mean"]
                   for c in cert["tasks"][t]["policies"]["VLA-JEPA"]["per_cell"] if c["cell"] != "bench"}
            keep = [c for c, v in per.items() if v >= float(key)]
            pt = xcells.get((int(t), (0.0, 0.0)))
            fv = [sum(xcells[(int(t), c)]) / len(xcells[(int(t), c)])
                  for c in keep if (int(t), c) in xcells]
            if not keep:
                continue
            if not pt or len(fv) != len(keep):
                raise SystemExit("missing X-VLA rows at tau=%s task=%s" % (key, t))
            bm = sum(pt) / len(pt)
            fm = sum(fv) / len(fv)
            bs.append(bm)
            fs.append(fm)
            pairs_over[key] += int(bm > fm)
            total_rows[key] += 1
        field["X-VLA"][key] = sum(fs) / len(fs)
        xb.append(sum(bs) / len(bs))
    # The standard score is the ten-task mean, the same population as the other rows and Tables 2
    # and 10 (it had averaged the per-threshold means, mixing in the eight tasks kept at 90%).
    standard["X-VLA"] = xb[0]

    for k in thresholds:
        if total_rows[k] != 5 * len(defined_tasks[k]):
            raise SystemExit("rows %d at tau=%s do not match %d defined tasks" % (total_rows[k], k, len(defined_tasks[k])))

    # Pinned episode records: default horizon (six models) and h=10 (the five ranked models).
    ep_def = load(["C2_pinned_episodes.jsonl.gz"], "state_default")
    ep_ten = load(["C3_pinned_episodes.jsonl.gz", "BREADTH_h10_pinned_episodes.jsonl.gz"], "state_h10")

    def rate(data, key):
        return data[key].sum() / (STATES * SEEDS)

    def compare(ref_data, ref, data, models, tau_value):
        """Per-task standard and reference-selected success of each model other than the reference;
        tasks on which the reference keeps no condition are left out."""
        out = {}
        for t in range(10):
            keep = [c for (m, tt, c) in ref_data if m == ref and tt == t and c != STANDARD
                    and rate(ref_data, (m, t, c)) >= tau_value]
            if not keep:
                continue
            for p in models:
                if p != ref:
                    out[(p, t)] = (rate(data, (p, t, STANDARD)),
                                   sum(rate(data, (p, t, c)) for c in keep) / len(keep))
        return out

    def check_ties(rows, where):
        for (p, t), (b, f) in rows.items():
            if not f < b and not (b == f == 1.0):
                raise SystemExit("%s task %d %s: standard %.3f, selected %.3f is not a tie at 100%%"
                                 % (p, t, where, b, f))

    # The default columns above, recomputed from the episodes, must agree with the snapshots.
    for key in thresholds:
        rows = compare(ep_def, "VLA-JEPA", ep_def, C.RANKED5, float(key))
        for p in C.RANKED5:
            fs = [rows[(p, t)][1] for t in range(10) if (p, t) in rows]
            if abs(sum(fs) / len(fs) - field[p][key]) > 5e-4:
                raise SystemExit("pinned default %s at %s disagrees with the snapshot" % (p, key))

    standard10, field10, over10, rows10, tied10 = {}, {p: {} for p in C.RANKED5}, {}, {}, {}
    for key in thresholds:
        rows = compare(ep_def, "VLA-JEPA", ep_ten, C.RANKED5, float(key))
        check_ties(rows, "at h=10, threshold %s" % key)
        over10[key] = sum(f < b for b, f in rows.values())
        rows10[key] = len(rows)
        tied10[key] = sorted({p for (p, t), (b, f) in rows.items() if not f < b})
        for p in C.RANKED5:
            fs = [rows[(p, t)][1] for t in range(10) if (p, t) in rows]
            field10[p][key] = sum(fs) / len(fs)
    for p in C.RANKED5:
        standard10[p] = sum(rate(ep_ten, (p, t, STANDARD)) for t in range(10)) / 10
    h10 = json.loads((ROOT / "data" / "horizon_support.json").read_text())
    for p in C.RANKED5:
        tab2 = [h10[p][str(t)] for t in range(10)]
        if (abs(standard10[p] - sum(r["bench"] for r in tab2) / 10) > 1e-5
                or abs(field10[p]["0.75"] - sum(r["field"] for r in tab2) / 10) > 1e-5):
            raise SystemExit("h=10 values of %s disagree with data/horizon_support.json (Table 2)" % p)

    # Alternative references: every other model at the horizon compared, left out of its own row.
    swap = {}
    for label, data, models in [("Def", ep_def, ["VLA-JEPA"] + C.RANKED5), ("Ten", ep_ten, C.RANKED5)]:
        below = scored = 0
        refs = [p for p in C.RANKED5]
        for ref in refs:
            for key in thresholds:
                rows = compare(data, ref, data, models, float(key))
                check_ties(rows, "under reference %s, %s" % (ref, label))
                below += sum(f < b for b, f in rows.values())
                scored += len(rows)
        swap[label] = (below, scored)

    all_tasks = set(tau["records"][thresholds[0]]["tasks"])
    dropped = sorted(all_tasks - defined_tasks["0.90"], key=int)
    (ROOT / "tables" / "app_threshold_numbers.tex").write_text(
        "% Generated by scripts/build_app_threshold.py.\n"
        + r"\newcommand{\TauNinetyDropped}{%s}" % " and ".join(dropped) + "\n"
        + r"\newcommand{\RefSwapBelowDef}{%d}" % swap["Def"][0] + "\n"
        + r"\newcommand{\RefSwapRowsDef}{%d}" % swap["Def"][1] + "\n"
        + r"\newcommand{\RefSwapBelowTen}{%d}" % swap["Ten"][0] + "\n"
        + r"\newcommand{\RefSwapRowsTen}{%d}" % swap["Ten"][1] + "\n")
    rows = []
    for p in C.RANKED5:
        rows.append(" & ".join([C.NAME[p], C.pct(standard[p])]
                                + [C.pct(field[p][k]) for k in thresholds]
                                + [C.pct(standard10[p])]
                                + [C.pct(field10[p][k]) for k in thresholds]) + r" \\")
    rows.append(r"\midrule")
    rows.append(" & ".join(["Tasks with a kept condition", "--"]
                            + ["%d" % len(defined_tasks[k]) for k in thresholds] + ["--"]
                            + ["%d" % len(defined_tasks[k]) for k in thresholds]) + r" \\")
    rows.append(" & ".join(["Pairs with standard above", "--"]
                            + ["%d/%d" % (pairs_over[k], total_rows[k]) for k in thresholds] + ["--"]
                            + ["%d/%d" % (over10[k], rows10[k]) for k in thresholds]) + r" \\")

    header = ("% Generated by scripts/build_app_threshold.py from "
               "source_snapshots/tau_sensitivity.json, source_snapshots/multitask_certification.json "
               "and source_snapshots/xvla_support_rows.txt (as scripts/build_tau_table.py), and "
               "data/pinned/{C2,C3,BREADTH_h10}_pinned_episodes.jsonl.gz for h=10.\n")
    table = "\n".join([
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c}{Default $h$} & \multicolumn{4}{c}{$h=10$} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\multirow{2}{*}{Model} & \multirow{2}{*}{Standard} & \multicolumn{3}{c}{Threshold} & \multirow{2}{*}{Standard} & \multicolumn{3}{c}{Threshold} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){7-9}",
        r"& & 50\% & 75\% & 90\% & & 50\% & 75\% & 90\% \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}"])
    (ROOT / "tables" / "app_threshold.tex").write_text(header + table + "\n")
    print("wrote tables/app_threshold.tex: pairs-over default %s, h=10 %s (ties %s); swap %s"
          % (pairs_over, over10, tied10, swap))


if __name__ == "__main__":
    main()
