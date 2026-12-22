#!/usr/bin/env python3
"""A small suite average is not the same thing as a policy the repair leaves alone.

The instruction matrix reports one number per policy and suite, and the two SmolVLA variants carry
the largest of them. Read without qualification that invites the conclusion that the other eight are
insensitive to the repair. The per-factor records say otherwise: a suite average near zero can be
the sum of category effects of both signs that cancel.

This finds the policy--suite cells where that happens, by comparing the suite average against the
range of its own per-category effects. Nothing is reweighted: the suite average stays exactly as the
benchmark aggregates it, and the category effects are reported beside it.

The example the text prints is chosen by rule, the cell with the largest category range among those
whose suite average is within the quiet band, so it cannot drift to a different cell unnoticed.

Input: source_snapshots/instruction_by_factor.json. Writes tables/instruction_subgroups.tex
(macros) and tables/instruction_subgroup_table.tex.
"""
import json
from pathlib import Path

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
QUIET = 2.0          # a suite average this small is what the text calls little changed
SHOW = {"pi0": r"$\piz$", "pi05": r"$\pif$", "smolvla": "SmolVLA", "smolvla_plus": "SmolVLA-LP",
        "evo1": "EVO-1", "xvla": "X-VLA", "vlajepa": "VLA-JEPA", "molmoact2": "MolmoAct2",
        "oft": "OpenVLA-OFT", "oftplus_sii": r"OpenVLA-OFT$^{+}$", "oftplus": r"OpenVLA-OFT$^{+}$"}
SUITE = {"libero_object": "Object", "libero_spatial": "Spatial", "libero_goal": "Goal",
         "libero_10": "Long"}
# The record's own family keys, spelled for a reader.
FAMILY = {"tb": "table and background", "table": "table texture", "light": "lighting",
          "add": "added objects", "view+initstate": "camera and initial state",
          "view+initstate+noise": "camera, initial state and sensor noise",
          "language+view+initstate": "rewritten language",
          "level1": "severity 1", "level2": "severity 2", "level3": "severity 3",
          "level4": "severity 4", "level5": "severity 5"}
SMOL = {"smolvla", "smolvla_plus"}
# All twelve families are disjoint: on every suite their instance counts sum exactly to the suite
# total, so the severity group is a further set of instances and not a second labelling of the same
# ones. The check in main() settles that and runs every time.
#
# Size, not disjointness, is what decides which families can carry the claim. The severity strata
# hold 35 to 40 instances, where a paired difference of rates is resolved to about +-22 points, so
# a 20-point estimate there sits inside its own noise. The spread is taken over families large
# enough to resolve an effect of the size the text claims; the cut is on resolution, fixed before
# looking at which cells it keeps.
MIN_N = 100          # ~+-14 points at the worst case, against a 10-point claim


def main():
    d = json.loads((ROOT / "source_snapshots" / "instruction_by_factor.json").read_text())
    for suite, fams in d.items():
        counted = sum(v["n_instances"] for f, v in fams.items() if f != "ALL")
        if counted != fams["ALL"]["n_instances"]:
            raise SystemExit("%s: the families hold %d instances against a suite of %d, so they do "
                             "not partition it and a spread across them would double count"
                             % (suite, counted, fams["ALL"]["n_instances"]))
    rows = []
    for suite, fams in d.items():
        pols = {p for f, v in fams.items() if f != "ALL" for p in v.get("cells", {})}
        for pol in pols:
            per = {f: v["cells"][pol]["delta_pp"] for f, v in fams.items()
                   if f != "ALL" and v["n_instances"] >= MIN_N and pol in v.get("cells", {})}
            size = {f: fams[f]["n_instances"] for f in per}
            if len(per) < 2 or pol.endswith("_h10"):
                continue
            avg = fams.get("ALL", {}).get("cells", {}).get(pol, {}).get("delta_pp")
            if avg is None:
                continue
            lo, hi = min(per, key=per.get), max(per, key=per.get)
            rows.append({"suite": suite, "policy": pol, "suite_mean": avg,
                         "lo_family": lo, "lo": per[lo], "lo_n": size[lo],
                         "hi_family": hi, "hi": per[hi], "hi_n": size[hi],
                         "span": per[hi] - per[lo]})

    quiet = [r for r in rows if abs(r["suite_mean"]) <= QUIET and r["policy"] not in SMOL]
    if not quiet:
        raise SystemExit("no policy has a quiet suite average; the paragraph has no subject")
    pick = max(quiet, key=lambda r: r["span"])
    widest = max(rows, key=lambda r: r["span"])

    lines = [r"\newcommand{\SubQuietBand}{%.1f}" % QUIET,
             r"\newcommand{\SubQuietCells}{%d}" % len(quiet),
             r"\newcommand{\SubSpanOver}{%d}" % sum(1 for r in quiet if r["span"] >= 10.0),
             r"\newcommand{\SubPolicy}{%s}" % SHOW.get(pick["policy"], pick["policy"]),
             r"\newcommand{\SubSuite}{%s}" % SUITE[pick["suite"]],
             r"\newcommand{\SubMean}{%+.1f}" % pick["suite_mean"],
             r"\newcommand{\SubHi}{%+.1f}" % pick["hi"],
             r"\newcommand{\SubHiFamily}{%s}" % FAMILY.get(pick["hi_family"], pick["hi_family"]),
             r"\newcommand{\SubLo}{%+.1f}" % pick["lo"],
             r"\newcommand{\SubLoFamily}{%s}" % FAMILY.get(pick["lo_family"], pick["lo_family"]),
             r"\newcommand{\SubSpan}{%.1f}" % pick["span"],
             r"\newcommand{\SubMinN}{%d}" % MIN_N,
             r"\newcommand{\SubHiN}{%d}" % pick["hi_n"],
             r"\newcommand{\SubLoN}{%d}" % pick["lo_n"],
             r"\newcommand{\SubWidestSpan}{%.1f}" % widest["span"]]
    (ROOT / "tables" / "instruction_subgroups.tex").write_text(
        "% Generated by scripts/build_instruction_subgroups.py.\n" + "\n".join(lines) + "\n")

    unknown = sorted({r["policy"] for r in rows} - set(SHOW))
    if unknown:
        raise SystemExit("no display name for: %s; its key would reach the table verbatim"
                         % ", ".join(unknown))

    quiet.sort(key=lambda r: -r["span"])
    body = []
    for r in quiet[:6]:
        body.append(" & ".join([SHOW.get(r["policy"], r["policy"]), SUITE[r["suite"]],
                                "%+.1f" % r["suite_mean"],
                                "%+.1f (%s, $n{=}%d$)" % (r["hi"], FAMILY.get(r["hi_family"], r["hi_family"]), r["hi_n"]),
                                "%+.1f (%s, $n{=}%d$)" % (r["lo"], FAMILY.get(r["lo_family"], r["lo_family"]), r["lo_n"])])
                    + r" \\")
    (ROOT / "tables" / "instruction_subgroup_table.tex").write_text(
        "% Generated by scripts/build_instruction_subgroups.py.\n"
        r"\begin{tabular}{llrll}" "\n" r"\toprule" "\n"
        r"Policy & Suite & Suite mean & Largest positive family & Largest negative family \\" "\n"
        r"\midrule" "\n" + "\n".join(body) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")

    print("%d policy-suite cells outside the SmolVLA pair have a suite average within %.1f points"
          % (len(quiet), QUIET))
    print("of those, %d span at least 10 points across perturbation families"
          % sum(1 for r in quiet if r["span"] >= 10.0))
    for r in quiet[:6]:
        print("  %-12s %-8s mean %+5.1f   %+6.1f (%s) .. %+6.1f (%s)"
              % (r["policy"], SUITE[r["suite"]], r["suite_mean"], r["hi"], r["hi_family"],
                 r["lo"], r["lo_family"]))


if __name__ == "__main__":
    main()
