#!/usr/bin/env python3
"""The instruction effect per configuration and suite: paired counts from the folded tables.

    python3 paired_counts.py --tables-dir DIR --labels-dir DIR --out-dir DIR

For every column <p> of eval_table_libero_plus_<suite>.csv that has a repaired twin <p>_cleanlang,
on the instances where both arms have an outcome (paired n): the successes under each instruction,
the instances gained and lost by the repair, the two rates and their difference in points
(repaired minus original), McNemar's exact two-sided p on the discordant pairs, and the same
difference on the control family, the rewritten-language instances whose instruction carries no
filename encoding (labels_<suite>.csv, instruction_polluted = 0).

Outputs in --out-dir:
  paired_counts.csv           one row per (configuration, suite), every column that has both arms
  instruction_effects.json    the same rows for the matrix configurations, as the tables consume them
  instruction_matrix.txt      the ten-by-four matrix of effects in points, one decimal
  instruction_matrix_numbers.tex   the macros quoted from the matrix (see below)

Macro definitions, all from the one-decimal matrix cells: MaxPromptEffect = largest effect over the
matrix; InstrSmolMin/Max and InstrSmolPlusMin/Max = the range of the SmolVLA and SmolVLA+ rows;
InstrOtherMax = largest |effect| over the eight other configurations; InstrQuietCount = how many of
those eight stay within QUIET_CUT points on every suite, InstrQuietBand = the largest |effect| among
them; the Object rates before and after the repair for SmolVLA+ and pi0, and pi0.5's Object effect.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path

SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
SHOW = {"libero_object": "Object", "libero_spatial": "Spatial", "libero_goal": "Goal", "libero_10": "Long"}
# The matrix's configurations, in its column order.
MATRIX = ["pi0", "pi05", "smolvla", "smolvla_plus", "vlajepa", "molmoact2", "evo1", "xvla", "oft", "oftplus_sii"]
SHOWN = {"pi0": r"$\pi_0$", "pi05": r"$\pi_{0.5}$", "smolvla": "SmolVLA", "smolvla_plus": "SmolVLA+",
         "vlajepa": "VLA-JEPA", "molmoact2": "MolmoAct2", "evo1": "EVO-1", "xvla": "X-VLA",
         "oft": "OpenVLA-OFT", "oftplus_sii": "OpenVLA-OFT+"}
SMOL = {"smolvla", "smolvla_plus"}
QUIET_CUT = 1.9


def mcnemar(b, c):
    """Two-sided exact McNemar p for discordant counts b (gained) and c (lost), summed in log space."""
    n = b + c
    if not n:
        return 1.0
    k = min(b, c)
    lt = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0) for i in range(k + 1)]
    top = max(lt)
    return min(1.0, 2.0 * math.exp(top) * sum(math.exp(t - top) for t in lt))


def suite_counts(suite, tables_dir, labels_dir):
    """[row dict per configuration with both arms] for one suite."""
    rows = {int(r["instance"]): r for r in csv.DictReader(open(Path(tables_dir) / ("eval_table_libero_plus_%s.csv" % suite)))}
    lab = {int(r["instance"]): r for r in csv.DictReader(open(Path(labels_dir) / ("labels_%s.csv" % suite)))}
    cols = [c for c in next(iter(rows.values())) if c != "instance"]
    policies = sorted(c for c in cols if not c.endswith("_cleanlang") and c + "_cleanlang" in cols)
    out = []
    for p in policies:
        both = [i for i, r in rows.items() if r.get(p) in ("0", "1") and r.get(p + "_cleanlang") in ("0", "1")]
        if not both:
            continue
        a = sum(int(rows[i][p]) for i in both); b = sum(int(rows[i][p + "_cleanlang"]) for i in both)
        g = sum(1 for i in both if rows[i][p] == "0" and rows[i][p + "_cleanlang"] == "1")
        l = sum(1 for i in both if rows[i][p] == "1" and rows[i][p + "_cleanlang"] == "0")
        ctl = [i for i in both if lab.get(i, {}).get("instruction_polluted") == "0"]
        cd = (100.0 * (sum(int(rows[i][p + "_cleanlang"]) for i in ctl) - sum(int(rows[i][p]) for i in ctl)) / len(ctl)) if ctl else float("nan")
        n = len(both)
        out.append(dict(policy=p, suite=suite, n=n, shipped_successes=a, repaired_successes=b, gained=g, lost=l,
                        shipped_pct=100.0 * a / n, repaired_pct=100.0 * b / n, delta_pp=100.0 * (b - a) / n,
                        mcnemar_p=mcnemar(g, l), control_n=len(ctl), control_delta_pp=cd))
    return out


def fmt(x):
    return "%.1f" % x


def matrix_macros(effects):
    """Macros from the one-decimal matrix, as the tables print it."""
    cell = {(r["policy"], r["suite"]): r for r in effects}
    missing = [(p, s) for p in MATRIX for s in SUITES if (p, s) not in cell]
    if missing:
        return None, missing
    rounded = {(p, s): float(fmt(cell[(p, s)]["delta_pp"])) for p in MATRIX for s in SUITES}
    worst = {p: max(abs(rounded[(p, s)]) for s in SUITES) for p in MATRIX if p not in SMOL}
    quiet = [p for p in MATRIX if p in worst and worst[p] <= QUIET_CUT]
    m = [("MaxPromptEffect", fmt(max(cell[(p, s)]["delta_pp"] for p in MATRIX for s in SUITES))),
         ("InstrQuietCount", str(len(quiet))),
         ("InstrQuietBand", fmt(max(worst[p] for p in quiet)) if quiet else "0.0"),
         ("InstrOtherMax", fmt(max(worst.values()))),
         ("InstrSmolMin", fmt(min(cell[("smolvla", s)]["delta_pp"] for s in SUITES))),
         ("InstrSmolMax", fmt(max(cell[("smolvla", s)]["delta_pp"] for s in SUITES))),
         ("InstrSmolPlusMin", fmt(min(cell[("smolvla_plus", s)]["delta_pp"] for s in SUITES))),
         ("InstrSmolPlusMax", fmt(max(cell[("smolvla_plus", s)]["delta_pp"] for s in SUITES))),
         ("ObjectSmolPlusBefore", fmt(cell[("smolvla_plus", "libero_object")]["shipped_pct"])),
         ("ObjectSmolPlusAfter", fmt(cell[("smolvla_plus", "libero_object")]["repaired_pct"])),
         ("ObjectPiZeroBefore", fmt(cell[("pi0", "libero_object")]["shipped_pct"])),
         ("ObjectPiZeroAfter", fmt(cell[("pi0", "libero_object")]["repaired_pct"])),
         ("ObjectPiFivePromptGain", fmt(cell[("pi05", "libero_object")]["delta_pp"]))]
    return m, quiet


def signed(x):
    s = "%+.1f" % x
    return s.replace("-", "$-$") if s.startswith("-") else s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    work = os.environ.get("WORK_ROOT")
    results = os.path.join(work, "results") if work else None
    ap.add_argument("--tables-dir", default=results, required=not results, help="eval_table_libero_plus_<suite>.csv (default $WORK_ROOT/results)")
    ap.add_argument("--labels-dir", default=results, required=not results, help="labels_<suite>.csv (default $WORK_ROOT/results)")
    ap.add_argument("--out-dir", default=results, required=not results, help="output directory (default $WORK_ROOT/results)")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    effects = []
    for suite in SUITES:
        if not (Path(a.tables_dir) / ("eval_table_libero_plus_%s.csv" % suite)).is_file():
            print("%s: no table, skipped" % suite)
            continue
        rows = suite_counts(suite, a.tables_dir, a.labels_dir)
        effects += rows
        print("SUITE %s: %d configurations with both conditions" % (suite, len(rows)))
        print("%-18s %7s %9s %9s %8s %7s %6s %10s %9s" % ("policy", "paired", "original", "repaired", "delta", "gained", "lost", "p", "control"))
        for r in rows:
            print("%-18s %7d %8.1f%% %8.1f%% %+7.1f %7d %6d %10.2g %+8.1f"
                  % (r["policy"], r["n"], r["shipped_pct"], r["repaired_pct"], r["delta_pp"], r["gained"], r["lost"],
                     r["mcnemar_p"], r["control_delta_pp"]))

    fields = ["policy", "suite", "n", "shipped_successes", "repaired_successes", "gained", "lost",
              "shipped_pct", "repaired_pct", "delta_pp", "mcnemar_p", "control_n", "control_delta_pp"]
    with (out / "paired_counts.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in effects:
            w.writerow({k: ("%.6f" % r[k] if isinstance(r[k], float) else r[k]) for k in fields})
    matrix_rows = [r for r in effects if r["policy"] in MATRIX or r["policy"].endswith("_h10")]
    (out / "instruction_effects.json").write_text(json.dumps(
        [{k: r[k] for k in ("policy", "suite", "n", "shipped_successes", "repaired_successes", "shipped_pct",
                            "repaired_pct", "delta_pp", "gained", "lost")} for r in matrix_rows], indent=1) + "\n")

    cell = {(r["policy"], r["suite"]): r for r in effects}
    lines = ["%-8s " % "Suite" + " ".join("%14s" % p for p in MATRIX)]
    for s in SUITES:
        lines.append("%-8s " % SHOW[s] + " ".join("%14s" % (("%+.1f" % cell[(p, s)]["delta_pp"]) if (p, s) in cell else "-") for p in MATRIX))
    (out / "instruction_matrix.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    macros, quiet = matrix_macros(effects)
    if macros is None:
        print("\nmatrix incomplete (missing %s); macros not written" % quiet[:4])
        return
    tex = ["% Generated by paired_counts.py from eval_table_libero_plus_<suite>.csv and labels_<suite>.csv."]
    tex += [r"\newcommand{\%s}{%s}" % kv for kv in macros]
    table = [r"\begin{tabular}{l" + "r" * len(MATRIX) + "}", r"\toprule",
             "Suite & " + " & ".join(SHOWN[p] for p in MATRIX) + r" \\", r"\midrule"]
    for s in SUITES:
        table.append(SHOW[s] + " & " + " & ".join(signed(cell[(p, s)]["delta_pp"]) for p in MATRIX) + r" \\")
    table += [r"\bottomrule", r"\end{tabular}"]
    (out / "instruction_matrix_numbers.tex").write_text("\n".join(tex) + "\n")
    (out / "instruction_matrix.tex").write_text(tex[0] + "\n" + "\n".join(table) + "\n")
    print("\nquiet configurations (|effect| <= %.1f on every suite): %s" % (QUIET_CUT, ", ".join(quiet)))
    for k, v in macros:
        print("  %-24s %s" % (k, v))


if __name__ == "__main__":
    main()
