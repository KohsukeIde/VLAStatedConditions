#!/usr/bin/env python3
"""Take the neutral-suffix arm from the cluster aggregator into the paper's data directory.

Every arm is 500 episodes over ten tasks against a 500-episode clean baseline on the same tasks, so
the difference is between two measurements of the same size. An arm that is short is refused rather
than written, because the comparison the paper makes is with endpoints measured at that budget.

  ssh <cluster> 'cd <campaign> && python3 scratch/aggregate_suffix.py' 2>/dev/null > /tmp/suffix.json
  python3 scripts/import_suffix_curve.py /tmp/suffix.json

Writes data/suffix_curve.json and tables/suffix_numbers.tex.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SHOW = {"pi0": r"$\pi_0$", "pi05": r"$\pi_{0.5}$", "smolvla": "SmolVLA",
        "smolvla_plus": "SmolVLA-LP", "evo1": "EVO-1", "xvla": "X-VLA",
        "vlajepa": "VLA-JEPA", "molmoact2": "MolmoAct2"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", type=Path)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    # The baseline is the k=0 arm of this same pipeline: the wrapper appends nothing, so the
    # instruction is the benchmark's own, and the difference from a suffixed arm is the suffix and
    # nothing else. The released endpoint of the standard calibration was used for this until the
    # control ran, which mixed the suffix effect with the difference between two evaluation
    # implementations. On seven of the eight policies that difference is under two points; on pi_0
    # it is 23.6, and it dominated everything the arm reported for that policy.
    #
    # The calibration endpoint is kept beside it as an agreement check, never as the control.
    e0 = json.loads((ROOT / "data" / "e0_calibration.json").read_text())
    calib = {(r["policy"], r["suite"]): r for r in e0 if r["condition"] == "released"}
    zero = {}
    for r in json.loads(args.report.read_text()):
        if r.get("suffix_words") == 0:
            zero[(r["policy"], r["suite"])] = r["suffixed"]
    if not zero:
        raise SystemExit("the report carries no k=0 arm; the suffix effects have no control to be "
                         "measured against. Aggregate with ONLY_KS=0 and merge the reports.")
    clean = zero

    rows, refused = [], []
    for r in json.loads(args.report.read_text()):
        if r.get("suffix_words") == 0:
            continue                      # the baseline itself is not a point on the curve
        key = (r["policy"], r["suite"])
        base = clean.get(key)
        arm = r["suffixed"]
        if base is None:
            refused.append("%s: no k=0 control in this pipeline" % r["policy"])
            continue
        if base["n"] != 500 or arm["tasks"] != 10 or arm["n"] != 500:
            refused.append("%s k=%d: control %d episodes, suffixed %d tasks %d episodes"
                           % (r["policy"], r["suffix_words"], base["n"], arm["tasks"], arm["n"]))
            continue
        cal = calib.get(key)
        rows.append({"policy": r["policy"], "suite": r["suite"],
                     "suffix_words": r["suffix_words"],
                     "clean_pct": base["success_pct"],
                     "calibration_pct": cal["success_pct"] if cal else None,
                     "suffixed_pct": arm["success_pct"],
                     "delta_pp": round(arm["success_pct"] - base["success_pct"], 1),
                     "n": arm["n"]})
    for line in refused:
        print("REFUSED %s" % line)
    if refused and not args.allow_partial:
        raise SystemExit("%d arms are short; rerun when they land, or pass --allow-partial"
                         % len(refused))
    if not rows:
        raise SystemExit("nothing complete to write")

    (ROOT / "data" / "suffix_curve.json").write_text(json.dumps(rows, indent=1) + "\n")

    worst = min(rows, key=lambda r: r["delta_pp"])
    best = max(rows, key=lambda r: r["delta_pp"])
    same_k = [r for r in rows if r["suffix_words"] == 8]
    macros = [
        r"\newcommand{\SufPolicies}{%d}" % len({r["policy"] for r in rows}),
        r"\newcommand{\SufKs}{%s}" % ", ".join(str(k) for k in sorted({r["suffix_words"] for r in rows})),
        r"\newcommand{\SufWorst}{%.1f}" % abs(worst["delta_pp"]),
        r"\newcommand{\SufWorstPolicy}{%s}" % SHOW.get(worst["policy"], worst["policy"]),
        r"\newcommand{\SufWorstK}{%d}" % worst["suffix_words"],
        r"\newcommand{\SufWorstFrom}{%.1f}" % worst["clean_pct"],
        r"\newcommand{\SufWorstTo}{%.1f}" % worst["suffixed_pct"],
        r"\newcommand{\SufBest}{%+.1f}" % best["delta_pp"],
    ]
    # Section 4.2 quotes the worst policy at two words, SmolVLA at two words and at the worst
    # policy's length, and pi_0.5 at that length.
    at = {(r["policy"], r["suffix_words"]): r for r in rows}
    macros += [r"\newcommand{\SufWorstTwoTo}{%.1f}" % at[worst["policy"], 2]["suffixed_pct"],
               r"\newcommand{\SufSmolFrom}{%.1f}" % at["smolvla", 2]["clean_pct"],
               r"\newcommand{\SufSmolTwoTo}{%.1f}" % at["smolvla", 2]["suffixed_pct"],
               r"\newcommand{\SufSmolTo}{%.1f}" % at["smolvla", worst["suffix_words"]]["suffixed_pct"],
               # The two-word losses, for a sentence that gives each model one number .
               r"\newcommand{\SufWorstTwoLoss}{%.1f}" % -at[worst["policy"], 2]["delta_pp"],
               r"\newcommand{\SufSmolTwoLoss}{%.1f}" % -at["smolvla", 2]["delta_pp"],
               r"\newcommand{\SufPiFiveLongLoss}{%.1f}"
               % abs(at["pi05", worst["suffix_words"]]["delta_pp"])]
    # How many policies the suffix leaves alone. The abstract states this count, and counting it by
    # eye got it wrong once: EVO-1 reads as unmoved at k=32 and moves 4.6 points at k=8.
    by_pol = {}
    for r in rows:
        by_pol.setdefault(r["policy"], []).append(abs(r["delta_pp"]))
    macros.append(r"\newcommand{\SufUnmoved}{%d}"
                  % sum(1 for v in by_pol.values() if max(v) < 1.0))
    # Split by size first and shape second. Ordering by shape alone calls MolmoAct2 a growing
    # response because 0.0, 0.6, 0.8 is monotone, which tells a reader nothing.
    LARGE = 10.0
    big = {p: v for p, v in by_pol.items() if max(v) >= LARGE}
    small = {p: v for p, v in by_pol.items() if max(v) < LARGE}
    order = sorted(big, key=lambda p: -max(by_pol[p]))
    grows = [p for p in big if sorted(big[p]) == big[p]]
    quiet = {"xvla", "vlajepa", "molmoact2"}
    biggest_k = max(r["suffix_words"] for r in rows)
    at_worst = max(abs(r["delta_pp"]) for r in rows
                   if r["policy"] in quiet and r["suffix_words"] == biggest_k)
    macros += [r"\newcommand{\SufQuietAtWorstK}{%.1f}" % at_worst,
               r"\newcommand{\SufLargeCount}{%d}" % len(big),
               r"\newcommand{\SufLargeNames}{%s}"
               % ", ".join(SHOW.get(p, p) for p in order),
               r"\newcommand{\SufLargeGrowing}{%d}" % len(grows),
               r"\newcommand{\SufSmallCount}{%d}" % len(small),
               r"\newcommand{\SufSmallMax}{%.1f}" % max(max(v) for v in small.values())]

    if same_k:
        lo = min(same_k, key=lambda r: r["delta_pp"])
        hi = max(same_k, key=lambda r: r["delta_pp"])
        macros += [
            r"\newcommand{\SufEightPolicies}{%d}" % len(same_k),
            r"\newcommand{\SufEightSpread}{%.1f}" % (hi["delta_pp"] - lo["delta_pp"]),
            r"\newcommand{\SufEightWorst}{%+.1f}" % lo["delta_pp"],
        ]
    # The per-arm table the Results point at: the agreement check, the control the effects are
    # measured against, and each suffixed rate.
    ks = sorted({r["suffix_words"] for r in rows})
    lines = []
    for pol in sorted({r["policy"] for r in rows},
                      key=lambda p: -max(abs(r["delta_pp"]) for r in rows if r["policy"] == p)):
        at = {r["suffix_words"]: r for r in rows if r["policy"] == pol}
        first = at[ks[0]]
        cells = [SHOW.get(pol, pol),
                 "%.1f" % first["calibration_pct"] if first["calibration_pct"] is not None else "--",
                 "%.1f" % first["clean_pct"]]
        for k in ks:
            cells.append("%.1f (%+.1f)" % (at[k]["suffixed_pct"], at[k]["delta_pp"]))
        lines.append(" & ".join(cells) + r" \\")
    (ROOT / "tables" / "suffix_arms.tex").write_text(
        "% Generated by scripts/import_suffix_curve.py.\n"
        r"\begin{tabular}{lrr" + "r" * len(ks) + "}\n" r"\toprule" "\n"
        + "Model & Standard evaluation & $k{=}0$ & "
        + " & ".join("$k{=}%d$" % k for k in ks) + r" \\" + "\n"
        + r"\midrule" + "\n" + "\n".join(lines) + "\n" r"\bottomrule" "\n"
        r"\end{tabular}" "\n")

    (ROOT / "tables" / "suffix_numbers.tex").write_text(
        "% Generated by scripts/import_suffix_curve.py.\n" + "\n".join(macros) + "\n")

    print("wrote %d arms over %d policies" % (len(rows), len({r["policy"] for r in rows})))
    print("worst %s at k=%d: %.1f to %.1f (%.1f points)"
          % (worst["policy"], worst["suffix_words"], worst["clean_pct"], worst["suffixed_pct"],
             worst["delta_pp"]))


if __name__ == "__main__":
    main()
