#!/usr/bin/env python3
"""Does the instruction result depend on the two OpenVLA-OFT columns covering fewer instances?

The instruction matrix pairs every instance of a suite for eight of the ten policies and slightly
fewer for the two OpenVLA-OFT columns, whose runs are missing a record for some instances. A reader
is entitled to ask whether the difference between those columns and the rest is the intervention or
the population.

This answers it by re-running every policy on the intersection: the instances where both OFT columns
have a record under both instructions. Coverage and the change in each policy's effect are reported,
so the question is settled with a number rather than an assurance.

Input: source_snapshots/eval_table_libero_plus_<suite>.csv, one row per instance, one column per
policy and instruction condition. The bare column is the shipped instruction and the `_cleanlang`
column is the repaired one. Writes tables/oft_common_set.tex (macros) and prints the per-policy
table the appendix quotes.
"""
import csv
from pathlib import Path

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
SHORT = {"libero_object": "Object", "libero_spatial": "Spatial", "libero_goal": "Goal",
         "libero_10": "Long"}
# The panel as the matrix prints it, in its column order. The OFT pair defines the subset, so the
# question is what happens to the other eight.
PANEL = ["pi0", "pi05", "smolvla", "smolvla_plus", "evo1", "xvla", "vlajepa", "molmoact2"]
OFT = ["oft", "oftplus_sii"]
SMOL = {"smolvla", "smolvla_plus"}
# The paper prints display names, never the column key a record happens to use.
SHOWN = {"pi0": r"$\piz$", "pi05": r"$\pif$", "smolvla": "SmolVLA", "smolvla_plus": "SmolVLA-LP",
         "evo1": "EVO-1", "xvla": "X-VLA", "vlajepa": "VLA-JEPA", "molmoact2": "MolmoAct2"}


def read(suite):
    with (ROOT / "source_snapshots" / ("eval_table_libero_plus_%s.csv" % suite)).open() as fh:
        return list(csv.DictReader(fh))


def delta(rows, pol, keep=None):
    """Repaired minus shipped, in points, over the instances where both conditions have a record."""
    a = b = n = 0
    for i, r in enumerate(rows):
        if keep is not None and i not in keep:
            continue
        s, c = r.get(pol, ""), r.get(pol + "_cleanlang", "")
        if s == "" or c == "":
            continue
        n += 1
        a += int(s)
        b += int(c)
    if not n:
        raise SystemExit("%s has no paired instance" % pol)
    return 100.0 * (b - a) / n, n


def main():
    lines, worst_shift, worst_where = [], 0.0, None
    cover_lo, cover_hi = 1.0, 0.0
    print("%-12s %-9s %6s %6s %7s %7s %6s" % ("suite", "policy", "n all", "n sub", "all", "subset",
                                              "shift"))
    for suite in SUITES:
        rows = read(suite)
        keep = {i for i, r in enumerate(rows)
                if all(r.get(p, "") != "" and r.get(p + "_cleanlang", "") != "" for p in OFT)}
        cover = len(keep) / float(len(rows))
        cover_lo, cover_hi = min(cover_lo, cover), max(cover_hi, cover)
        for pol in PANEL:
            full, n_full = delta(rows, pol)
            sub, n_sub = delta(rows, pol, keep)
            shift = abs(sub - full)
            if shift > worst_shift:
                worst_shift, worst_where = shift, (SHORT[suite], pol)
            print("%-12s %-9s %6d %6d %+7.1f %+7.1f %6.1f"
                  % (SHORT[suite], pol, n_full, n_sub, full, sub, shift))
        # The separation the section rests on has to survive the restriction, not just the effects.
        subs = {p: delta(rows, p, keep)[0] for p in PANEL}
        smol_min = min(subs[p] for p in SMOL)
        other_max = max(abs(subs[p]) for p in subs if p not in SMOL)
        lines.append((SHORT[suite], len(keep), len(rows), smol_min, other_max))

    # The OFT columns' own paired counts, so the appendix states the population difference it is
    # about to test rather than an approximation of it. An earlier caption printed a lower bound
    # that is in none of these records.
    pair_lo = pair_hi = suite_lo = suite_hi = None
    for suite in SUITES:
        rows = read(suite)
        suite_lo = len(rows) if suite_lo is None else min(suite_lo, len(rows))
        suite_hi = len(rows) if suite_hi is None else max(suite_hi, len(rows))
        for p in OFT:
            n = sum(1 for r in rows if r.get(p, "") != "" and r.get(p + "_cleanlang", "") != "")
            pair_lo = n if pair_lo is None else min(pair_lo, n)
            pair_hi = n if pair_hi is None else max(pair_hi, n)

    def group(n):
        # A plain comma, because these are printed in text and the brace group the paper uses for
        # thousands in math mode would survive into the macro value and defeat anything reading it.
        return "{:,}".format(n)

    gap = min(r[3] - r[4] for r in lines)
    macros = [r"\newcommand{\OftPairMin}{%s}" % group(pair_lo),
              r"\newcommand{\OftPairMax}{%s}" % group(pair_hi),
              r"\newcommand{\OftSuiteMin}{%s}" % group(suite_lo),
              r"\newcommand{\OftSuiteMax}{%s}" % group(suite_hi),
              r"\newcommand{\OftSubCoverMin}{%.1f}" % (100 * cover_lo),
              r"\newcommand{\OftSubCoverMax}{%.1f}" % (100 * cover_hi),
              r"\newcommand{\OftSubShift}{%.1f}" % worst_shift,
              r"\newcommand{\OftSubShiftPolicy}{%s}" % SHOWN[worst_where[1]],
              r"\newcommand{\OftSubShiftSuite}{%s}" % worst_where[0],
              r"\newcommand{\OftSubSmolMin}{%.1f}" % min(r[3] for r in lines),
              r"\newcommand{\OftSubOtherMax}{%.1f}" % max(r[4] for r in lines),
              r"\newcommand{\OftSubGap}{%.1f}" % gap]
    (ROOT / "tables" / "oft_common_set.tex").write_text(
        "% Generated by scripts/build_oft_common_set.py.\n" + "\n".join(macros) + "\n")
    print()
    for name, k, n, smol_min, other_max in lines:
        print("%-8s common set %d of %d (%.1f%%); smallest SmolVLA effect %+.1f, "
              "largest other %.1f" % (name, k, n, 100.0 * k / n, smol_min, other_max))
    print("worst change in any policy's effect: %.1f points (%s, %s)"
          % (worst_shift, worst_where[0], worst_where[1]))


if __name__ == "__main__":
    main()
