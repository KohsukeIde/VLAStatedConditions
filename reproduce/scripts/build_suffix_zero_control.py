#!/usr/bin/env python3
"""The k=0 control: does the suffix path change the score when it appends nothing?

The neutral-suffix arm appends k words to standard LIBERO-Object's own correct instruction and runs
through a wrapper around the evaluation. Its baseline is each policy's released 500-episode
endpoint, which was produced by a different script. So a reader can ask whether the effect belongs
to the appended words or to the path that appends them.

At k=0 the wrapper appends nothing, so the instruction reaching the policy is byte-identical to the
baseline's. What remains between the two numbers is the evaluation path and a different random
stream. Both runs are 500 episodes over the same ten tasks, drawn independently, so the band a
difference should sit inside is the unpaired one; a policy outside it is the finding, and a policy
inside it is the control passing.

This is deliberately NOT folded into data/suffix_curve.json. k=0 is a control, not a point on the
dose curve, and adding it there would silently move \\SufKs, \\SufUnmoved and the spread the
abstract quotes.

  ssh <cluster> 'cd <campaign> && python3 scratch/aggregate_suffix.py' 2>/dev/null > /tmp/suffix.json
  python3 scripts/build_suffix_zero_control.py /tmp/suffix.json

Writes data/suffix_zero_control.json and tables/suffix_zero_numbers.tex.
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SUITE = "libero_object"
EXPECT = 500
Z = 1.96
SHOW = {"pi0": r"$\pi_0$", "pi05": r"$\pi_{0.5}$", "smolvla": "SmolVLA",
        "smolvla_plus": "SmolVLA-LP", "evo1": "EVO-1", "xvla": "X-VLA",
        "vlajepa": "VLA-JEPA", "molmoact2": "MolmoAct2"}


def band(p_a, n_a, p_b, n_b):
    """Half-width, in points, of the 95 per cent interval for a difference of two independent rates.

    Agresti--Caffo rather than Wald: one success and one failure are added to each arm before the
    variance is taken. A rate at the boundary is reachable here, EVO-1 scores 100.0 on this suite at
    ten actions per plan, and a Wald band there is exactly zero, which would put any difference at
    all outside it and report a control failure that is an artifact of the formula.
    """
    for v in (p_a, p_b):
        if not 0.0 <= v <= 100.0:
            raise SystemExit("a success rate outside [0, 100]: %r" % v)
    a = (p_a / 100.0 * n_a + 1.0) / (n_a + 2.0)
    b = (p_b / 100.0 * n_b + 1.0) / (n_b + 2.0)
    return 100.0 * Z * math.sqrt(a * (1 - a) / (n_a + 2.0) + b * (1 - b) / (n_b + 2.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", type=Path)
    ap.add_argument("--allow-partial", action="store_true",
                    help="write what is complete and name what is missing, for an arm still running")
    args = ap.parse_args()

    e0 = json.loads((ROOT / "data" / "e0_calibration.json").read_text())
    clean = {r["policy"]: r for r in e0 if r["condition"] == "released" and r["suite"] == SUITE}

    rows, refused = [], []
    for r in json.loads(args.report.read_text()):
        if r.get("suffix_words") != 0 or r.get("suite") != SUITE:
            continue
        base, arm = clean.get(r["policy"]), r["suffixed"]
        if base is None:
            refused.append("%s: no released endpoint in the calibration" % r["policy"])
            continue
        if base["n"] != EXPECT or arm.get("tasks") != 10 or arm["n"] != EXPECT:
            refused.append("%s: baseline %d episodes, control %s tasks %d episodes"
                           % (r["policy"], base["n"], arm.get("tasks"), arm["n"]))
            continue
        d = arm["success_pct"] - base["success_pct"]
        h = band(arm["success_pct"], arm["n"], base["success_pct"], base["n"])
        rows.append({"policy": r["policy"], "suite": SUITE,
                     "baseline_pct": base["success_pct"], "control_pct": arm["success_pct"],
                     "delta_pp": round(d, 1), "half_width_pp": round(h, 1),
                     "inside_band": abs(d) <= h, "n": arm["n"]})

    for line in refused:
        print("REFUSED %s" % line)
    if refused and not args.allow_partial:
        raise SystemExit("%d cell(s) are not at the %d-episode budget; rerun when they land, or "
                         "pass --allow-partial" % (len(refused), EXPECT))
    if not rows:
        raise SystemExit("no k=0 cells in the report")

    rows.sort(key=lambda r: -abs(r["delta_pp"]))
    (ROOT / "data" / "suffix_zero_control.json").write_text(json.dumps(rows, indent=1) + "\n")

    worst = rows[0]
    outside = [r for r in rows if not r["inside_band"]]
    macros = [
        r"\newcommand{\SufZeroPolicies}{%d}" % len(rows),
        r"\newcommand{\SufZeroWorst}{%.1f}" % abs(worst["delta_pp"]),
        r"\newcommand{\SufZeroWorstPolicy}{%s}" % SHOW.get(worst["policy"], worst["policy"]),
        r"\newcommand{\SufZeroBandMin}{%.1f}" % min(r["half_width_pp"] for r in rows),
        r"\newcommand{\SufZeroBandMax}{%.1f}" % max(r["half_width_pp"] for r in rows),
        r"\newcommand{\SufZeroInside}{%d}" % (len(rows) - len(outside)),
        r"\newcommand{\SufZeroOutside}{%d}" % len(outside),
    ]
    (ROOT / "tables" / "suffix_zero_numbers.tex").write_text(
        "% Generated by scripts/build_suffix_zero_control.py.\n" + "\n".join(macros) + "\n")

    print("%-12s %8s %8s %7s %7s %s" % ("policy", "baseline", "k=0", "delta", "band", "inside"))
    for r in rows:
        print("%-12s %8.1f %8.1f %+7.1f %7.1f %s"
              % (r["policy"], r["baseline_pct"], r["control_pct"], r["delta_pp"],
                 r["half_width_pp"], "yes" if r["inside_band"] else "NO"))
    print("\n%d of %d policies sit inside the unpaired 95%% band; largest departure %.1f points (%s)"
          % (len(rows) - len(outside), len(rows), abs(worst["delta_pp"]), worst["policy"]))
    if outside:
        print("OUTSIDE THE BAND: " + ", ".join(r["policy"] for r in outside)
              + " -- the control does not pass as stated; the appendix sentence has to say so")


if __name__ == "__main__":
    main()
