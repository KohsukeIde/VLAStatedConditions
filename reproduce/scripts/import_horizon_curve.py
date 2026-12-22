#!/usr/bin/env python3
"""Assemble the horizon curve from the swept endpoints and the ones already in the calibration.

Each policy contributes its own released setting and h=10 from data/e0_calibration.json, and h=5 and
h=25 from the sweep report the cluster aggregator prints. Every point is 500 episodes over ten
tasks, which is the budget the rest of the paper compares at; a point that is not is refused rather
than plotted at a different resolution from its neighbours.

  ssh <cluster> 'cd <campaign> && python3 scratch/aggregate_e0.py --policies pi0_h5 pi0_h25 ...' \\
      | tail -1 > /tmp/hcurve.json
  python3 scripts/import_horizon_curve.py /tmp/hcurve.json

Writes data/horizon_curve.json.
"""
import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
DEFAULT_H = {"pi0": 50, "pi05": 50, "smolvla": 50, "smolvla_plus": 50, "evo1": 50, "xvla": 30}
EXPECT = 500
SMOL = {"smolvla", "smolvla_plus"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", type=Path)
    ap.add_argument("--allow-partial", action="store_true",
                    help="write what is complete and name what is missing, for a sweep still running")
    args = ap.parse_args()

    out, refused = [], []
    for r in json.loads(args.report.read_text()):
        if "error" in r:
            refused.append("%s %s: %s" % (r.get("policy"), r.get("suite"), r["error"]))
            continue
        m = re.match(r"^(.*)_h(\d+)$", r["policy"])
        if not m:
            refused.append("%s: not a horizon endpoint" % r["policy"])
            continue
        pol, h = m.group(1), int(m.group(2))
        if r["n"] != EXPECT or r["tasks"] != 10:
            refused.append("%s h=%d %s: %d tasks, %d episodes"
                           % (pol, h, r["suite"], r["tasks"], r["n"]))
            continue
        out.append({"policy": pol, "suite": r["suite"], "horizon": h,
                    "n": r["n"], "success_pct": r["success_pct"]})

    e0 = json.loads((ROOT / "data" / "e0_calibration.json").read_text())
    for r in e0:
        if r["policy"] not in DEFAULT_H:
            continue
        h = DEFAULT_H[r["policy"]] if r["condition"] == "released" else 10
        if r["condition"] not in ("released", "h10"):
            continue
        row = {"policy": r["policy"], "suite": r["suite"], "horizon": h,
               "n": r["n"], "success_pct": r["success_pct"]}
        if r.get("missing"):
            row["missing"] = r["missing"]
        out.append(row)

    have = {(r["policy"], r["suite"], r["horizon"]) for r in out}
    want = {(p, s, h) for p in DEFAULT_H for s in
            ("libero_object", "libero_spatial", "libero_goal", "libero_10")
            for h in (5, 10, 25, DEFAULT_H[p])}
    missing = sorted(want - have)
    for line in refused:
        print("REFUSED %s" % line)
    if missing:
        print("MISSING %d of %d endpoints, e.g. %s" % (len(missing), len(want), missing[:4]))
        if not args.allow_partial:
            raise SystemExit("the curve is incomplete; rerun when the sweep lands, or pass "
                             "--allow-partial to draw what exists")
    (ROOT / "data" / "horizon_curve.json").write_text(json.dumps(out, indent=1) + "\n")

    # The crossing count is the claim the grid exists to answer, so it is derived here from the
    # endpoints rather than typed into the prose. A pair crosses when two horizons it was run at
    # put the policies in opposite orders and both of those differences are separated from zero,
    # which is the criterion the instruction arm uses. Counting sign changes alone would give a
    # larger number carried in part by differences the sample cannot resolve.
    #
    # The grid records hold a rate and a count, not per-episode outcomes, so the interval here
    # treats the two runs as independent. Two runs over the same initial states are positively
    # correlated, so this is the wider interval and the count it yields is the conservative one.
    def resolved(a, b, n_a, n_b):
        p_a, p_b = a / 100.0, b / 100.0
        d = p_a - p_b
        return d, abs(d) > 1.96 * math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)

    by, size = {}, {}
    for r in out:
        by.setdefault((r["policy"], r["suite"]), {})[r["horizon"]] = r["success_pct"]
        size.setdefault((r["policy"], r["suite"]), {})[r["horizon"]] = r["n"]
    suites = sorted({r["suite"] for r in out})
    pols = sorted({r["policy"] for r in out})
    crossings = compared = free = 0
    for s in suites:
        present = [p for p in pols if len(by.get((p, s), {})) >= 2]
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                shared = sorted(set(by[(a, s)]) & set(by[(b, s)]))
                if len(shared) < 2:
                    continue
                compared += 1
                signs = set()
                for h in shared:
                    d, ok = resolved(by[(a, s)][h], by[(b, s)][h],
                                     size[(a, s)][h], size[(b, s)][h])
                    if ok:
                        signs.add(1 if d > 0 else -1)
                if len(signs) > 1:
                    crossings += 1
                    # Every supported reversal under the instruction repair contains a
                    # SmolVLA variant, so a reader can read that result as one family's
                    # problem. The horizon reorderings that contain neither are the answer,
                    # and they are counted rather than asserted.
                    if a not in SMOL and b not in SMOL:
                        free += 1
    # The two public routes for the same weights. The LeRobot port the study runs carries
    # n_action_steps=50 for pi_0 and pi_0.5; the original authors' own LIBERO script runs 5. Both
    # points are on the grid, so the disagreement between the two distributions is measured, not
    # inferred, and the macros below are what the prose prints.
    route = {}
    for pol in ("pi0", "pi05"):
        d = {(r["suite"], r["horizon"]): r["success_pct"] for r in out if r["policy"] == pol}
        deltas = {s: round(d[(s, 5)] - d[(s, 50)], 1)
                  for s in {k[0] for k in d} if (s, 5) in d and (s, 50) in d}
        if deltas:
            route[pol] = deltas
    extra = []
    if "pi05" in route:
        v = route["pi05"]
        extra += [r"\newcommand{\RouteFiveMin}{%.1f}" % min(v.values()),
                  r"\newcommand{\RouteFiveMax}{%.1f}" % max(v.values()),
                  r"\newcommand{\RouteFiveSuites}{%d}" % len(v)]
    if "pi0" in route:
        v = route["pi0"]
        extra += [r"\newcommand{\RouteZeroMin}{%.1f}" % min(v.values()),
                  r"\newcommand{\RouteZeroMax}{%.1f}" % max(v.values())]

    # The per-cell table the appendix points at. The sweep's own budget is the claim a reader has
    # to be able to check, so every cell prints its episode count with its rate.
    SN = {"libero_object": "Object", "libero_spatial": "Spatial",
          "libero_goal": "Goal", "libero_10": "Long"}
    PN = {"pi0": r"$\pi_0$", "pi05": r"$\pi_{0.5}$", "smolvla": "SmolVLA",
          "smolvla_plus": "SmolVLA-LP", "evo1": "EVO-1", "xvla": "X-VLA"}
    grid = sorted({r["horizon"] for r in out})
    body = []
    for pol in sorted({r["policy"] for r in out}, key=lambda p: PN.get(p, p)):
        for suite in ("libero_object", "libero_spatial", "libero_goal", "libero_10"):
            at = {r["horizon"]: r for r in out if r["policy"] == pol and r["suite"] == suite}
            if not at:
                continue
            cells = [PN.get(pol, pol), SN[suite]]
            for h in grid:
                r = at.get(h)
                cells.append("%.1f" % r["success_pct"] if r else "--")
            body.append(" & ".join(cells) + r" \\")
    # A listed missing outcome (an aborted episode) does not change the design budget.
    sizes = sorted({r["n"] + len(r.get("missing", [])) for r in out})
    (ROOT / "tables" / "horizon_curve_cells.tex").write_text(
        "% Generated by scripts/import_horizon_curve.py.\n"
        r"\begin{tabular}{ll" + "r" * len(grid) + "}\n" r"\toprule" "\n"
        + "Model & Suite & " + " & ".join("$h{=}%d$" % h for h in grid) + r" \\" + "\n"
        + r"\midrule" + "\n" + "\n".join(body) + "\n" r"\bottomrule" "\n"
        r"\end{tabular}" "\n")
    if len(sizes) != 1:
        raise SystemExit("the sweep mixes episode counts %s; the appendix claims one budget" % sizes)

    # The endpoint comparison the Results state in prose. These were typed, which is how a cell
    # under re-measurement reaches five sentences without any of them moving when it is corrected.
    e0 = json.loads((ROOT / "data" / "e0_calibration.json").read_text())
    van = {(r["policy"], r["suite"], r["condition"]): r["success_pct"] for r in e0}
    suites = ("libero_object", "libero_spatial", "libero_goal", "libero_10")
    pol_v = sorted({k[0] for k in van})
    deltas = {p: [van[p, s, "h10"] - van[p, s, "released"] for s in suites
                  if (p, s, "h10") in van and (p, s, "released") in van] for p in pol_v}
    deltas = {p: v for p, v in deltas.items() if len(v) == len(suites)}
    flat = [d for v in deltas.values() for d in v]
    up = [p for p, v in deltas.items() if min(v) > 0]
    obj = lambda p, c: van[p, "libero_object", c]
    extra += [r"\newcommand{\VanDeltaMin}{%.1f}" % min(flat),
              r"\newcommand{\VanObjMin}{%+.1f}"
              % min(van[p, "libero_object", "h10"] - van[p, "libero_object", "released"]
                    for p in deltas),
              r"\newcommand{\VanDeltaMax}{%+.1f}" % max(flat),
              r"\newcommand{\VanUpAll}{%d}" % len(up),
              r"\newcommand{\VanUpMin}{%+.1f}" % min(d for p in up for d in deltas[p]),
              r"\newcommand{\VanPanel}{%d}" % len(deltas),
              r"\newcommand{\VanPiZeroObject}{%+.1f}"
              % (obj("pi0", "h10") - obj("pi0", "released")),
              r"\newcommand{\VanXvlaGoal}{%+.1f}"
              % (van["xvla", "libero_goal", "h10"] - van["xvla", "libero_goal", "released"]),
              r"\newcommand{\VanXvlaMin}{%+.1f}" % min(deltas["xvla"]),
              r"\newcommand{\VanXvlaMax}{%+.1f}" % max(deltas["xvla"]),
              r"\newcommand{\ObjPiZeroOverFiftyPts}{%.1f}"
              % abs(obj("pi0", "released") - obj("pi05", "released")),
              r"\newcommand{\ObjPiZeroOverTenPts}{%.1f}"
              % abs(obj("pi0", "h10") - obj("pi05", "h10")),
              r"\newcommand{\ObjPiZeroFiftySign}{%s}"
              % ("above" if obj("pi0", "released") > obj("pi05", "released") else "below"),
              r"\newcommand{\ObjPiFiveDefault}{%.1f}" % obj("pi05", "released"),
              r"\newcommand{\ObjPiFiveTen}{%.1f}" % obj("pi05", "h10"),
              r"\newcommand{\ObjPiFiveDefaultH}{%d}" % 50,
              r"\newcommand{\ObjPiZeroTenSign}{%s}"
              % ("above" if obj("pi0", "h10") > obj("pi05", "h10") else "below")]

    H = {"pi0": 50, "pi05": 50, "smolvla": 50, "smolvla_plus": 50, "evo1": 50, "xvla": 30,
         "molmoact2": 10, "vlajepa": 7, "oft": 8, "oftplus_sii": 8}
    # Within each suite, not pooled: the pooled figure takes its two extrema from different
    # suites, which is not the comparison an ordering comparison is about.
    rel = [(p, s) for (p, s, c) in van if c == "released"]
    gaps = []
    for s in suites:
        short = [van[p, q, "released"] for p, q in rel if q == s and H.get(p, 99) <= 30]
        long_ = [van[p, q, "released"] for p, q in rel if q == s and H.get(p, 99) == 50]
        if short and long_:
            gaps.append(min(short) - max(long_))
    extra += [r"\newcommand{\SepMin}{%.1f}" % min(gaps),
              r"\newcommand{\SepMax}{%.1f}" % max(gaps),
              r"\newcommand{\SepShort}{%d}"
              % len({p for p, s in rel if H.get(p, 99) <= 30}),
              r"\newcommand{\SepLong}{%d}"
              % len({p for p, s in rel if H.get(p, 99) == 50}),
              r"\newcommand{\SepPolicies}{%d}" % len({p for p, s in rel})]

    (ROOT / "tables" / "horizon_curve_numbers.tex").write_text(
        "% Generated by scripts/import_horizon_curve.py.\n"
        + "\n".join([r"\newcommand{\HCrossings}{%d}" % crossings,
                     r"\newcommand{\HCurvePolicies}{%d}" % len({r["policy"] for r in out}),
                     r"\newcommand{\HCurveCells}{%d}" % len(out),
                     r"\newcommand{\HCurveEpisodes}{%d}" % sizes[0],
                     r"\newcommand{\HComparedPairs}{%d}" % compared,
                     r"\newcommand{\HGridPolicies}{%d}" % len(pols),
                     r"\newcommand{\HCrossFree}{%d}" % free,
                     r"\newcommand{\HGrid}{%s}" % ", ".join(
                         str(h) for h in sorted({r["horizon"] for r in out}))] + extra) + "\n")
    print("wrote data/horizon_curve.json with %d endpoints over %d policies"
          % (len(out), len({r["policy"] for r in out})))
    print("pairs that change order: %d of %d compared, %d free of SmolVLA"
          % (crossings, compared, free))


if __name__ == "__main__":
    main()
