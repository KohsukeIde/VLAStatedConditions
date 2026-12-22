#!/usr/bin/env python3
"""Two answers to "a bounded scale cannot share an additive offset anyway".

The objection is fair and has to be met rather than argued with. A policy at 98% has less room to
fall than one at 69%, so per-policy changes measured in percentage points will differ somewhat even
if one mechanism is acting on all of them. Two things separate that explanation from ours.

The scale. The same residual is recomputed on the logit scale, where a shared multiplicative effect
on the odds is an additive offset and the ceiling is gone. If the departure survives there, "the
scale did it" does not account for it.

The floor. Even under a true common offset, the half-range of ten estimates is positive, because
each rate is measured on a finite sample. We fit the common-offset model to the observed data, then
simulate outcomes from the fitted model at the real per-suite instance counts and recompute the
half-range. The median over simulations is the residual that sampling noise alone produces. The two
arms are paired on the same instances, which makes their difference less variable than two
independent draws; simulating them independently therefore overstates the floor, and an observed
residual above it is above a conservative bound.

Input: data/instruction_effects.json and data/oft_author_update.json (per policy and suite: n, the
two rates). Writes tables/residual_scale.tex and tables/residual_scale_numbers.tex.
"""
import json
import math
import random
from pathlib import Path

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
SHOW = {"libero_object": "Object", "libero_spatial": "Spatial", "libero_goal": "Goal",
        "libero_10": "Long"}
PAIR = {"smolvla", "smolvla_plus"}
DRAWS = 2000
SEED = 20260920


def logit(p):
    # Haldane correction, so a cell at exactly 0 or 100 per cent still has a finite log odds. No
    # cell in the current data needs it; it is here so a future one does not crash the table.
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def half_range(values):
    return (max(values) - min(values)) / 2


def load():
    rows = {}
    for r in json.loads((ROOT / "data" / "instruction_effects.json").read_text()) + \
            json.loads((ROOT / "data" / "oft_author_update.json").read_text()):
        if r["policy"].endswith("_h10"):
            continue
        rows.setdefault(r["suite"], {})[r["policy"]] = (
            r["n"], r["shipped_pct"] / 100.0, r["repaired_pct"] / 100.0)
    return rows


def floor_for(cells, rng, scale):
    """Median half-range under the fitted common-offset model, in the units of `scale`."""
    if scale == "points":
        delta = [100.0 * (rep - shp) for _, shp, rep in cells]
        offset = sum(delta) / len(delta)
        target = [(n, shp, min(max(shp + offset / 100.0, 0.0), 1.0)) for (n, shp, _) in cells]
    else:
        delta = [logit(rep) - logit(shp) for _, shp, rep in cells]
        offset = sum(delta) / len(delta)
        target = [(n, shp, 1.0 / (1.0 + math.exp(-(logit(shp) + offset)))) for (n, shp, _) in cells]
    out = []
    for _ in range(DRAWS):
        sim = []
        for n, p_shp, p_rep in target:
            a = binom(n, p_shp, rng) / n
            b = binom(n, p_rep, rng) / n
            sim.append(100.0 * (b - a) if scale == "points" else logit(b) - logit(a))
        out.append(half_range(sim))
    out.sort()
    return out[len(out) // 2]


def binom(n, p, rng):
    """Normal approximation to a binomial count, clamped to the support.

    n is 2,388 to 2,590 here, so the approximation is accurate to well under one count, and it
    keeps 2,000 draws over four suites and two panels cheap enough to run inside the asset build.
    """
    m = n * p
    s = math.sqrt(max(n * p * (1 - p), 1e-9))
    return min(max(round(rng.gauss(m, s)), 0), n)


WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
         "nineteen", "twenty"]


def numeral(n):
    """Small counts read as words in this paper, and the ratio the text quotes is a small count."""
    return WORDS[n] if 0 <= n < len(WORDS) else str(n)


def main():
    rng = random.Random(SEED)
    data = load()
    panels = [("all ten policies", None), ("without the SmolVLA pair", PAIR)]
    lines, macros, residual = [], [], {}
    for label, drop in panels:
        row = [label]
        for suite in SUITES:
            cells = [v for p, v in sorted(data[suite].items()) if not drop or p not in drop]
            pts = half_range([100.0 * (rep - shp) for _, shp, rep in cells])
            lg = half_range([logit(rep) - logit(shp) for _, shp, rep in cells])
            f_pts = floor_for(cells, rng, "points")
            f_lg = floor_for(cells, rng, "logit")
            row.append("%.1f / %.1f" % (pts, f_pts))
            row.append("%.2f / %.2f" % (lg, f_lg))
            tag = "All" if drop is None else "NoSmol"
            key = SHOW[suite]
            residual.setdefault(tag, {})[key] = pts
            macros += [
                r"\newcommand{\Res%s%sPts}{%.1f}" % (tag, key, pts),
                r"\newcommand{\Res%s%sPtsFloor}{%.1f}" % (tag, key, f_pts),
                r"\newcommand{\Res%s%sLogit}{%.2f}" % (tag, key, lg),
                r"\newcommand{\Res%s%sLogitFloor}{%.2f}" % (tag, key, f_lg),
            ]
        lines.append(" & ".join(row) + r" \\")
    # How much further the full panel sits from one shared offset than the eight policies without
    # the SmolVLA pair. The text printed this ratio as two words typed by hand.
    ratios = [residual["All"][k] / residual["NoSmol"][k] for k in residual["All"]]
    # Printed to one decimal. Rounding either end to a word moves it the wrong way: the measured
    # ratios are 5.9 and 15.8, which read as "six to sixteen" if rounded outward and as "five to
    # fifteen" if floored, and both misstate an endpoint.
    macros += [r"\newcommand{\ResRatioMin}{%.1f}" % min(ratios),
               r"\newcommand{\ResRatioMax}{%.1f}" % max(ratios)]

    # The prose quotes the floor as a range over the panel it is talking about, so the range is
    # derived here rather than read off the table by eye.
    def span(tag, kind):
        vals = [float(m.split("{")[-1].rstrip("}")) for m in macros
                if m.startswith(r"\newcommand{\Res%s" % tag) and m.split("}")[0].endswith(kind)]
        return min(vals), max(vals)
    for tag in ("All", "NoSmol"):
        lo, hi = span(tag, "PtsFloor")
        macros += [r"\newcommand{\Res%sPtsFloorMin}{%.1f}" % (tag, lo),
                   r"\newcommand{\Res%sPtsFloorMax}{%.1f}" % (tag, hi)]
        lo, hi = span(tag, "LogitFloor")
        macros += [r"\newcommand{\Res%sLogitFloorMin}{%.2f}" % (tag, lo),
                   r"\newcommand{\Res%sLogitFloorMax}{%.2f}" % (tag, hi)]

    header = " & ".join(["Panel"] + ["%s (pts) & %s (logit)" % (SHOW[s], SHOW[s]) for s in SUITES])
    (ROOT / "tables" / "residual_scale.tex").write_text(
        "%% Generated by scripts/build_residual_scale_check.py (%d draws, seed %d).\n" % (DRAWS, SEED)
        + r"\begin{tabular}{l" + "cc" * len(SUITES) + "}\n" + r"\toprule" + "\n"
        + header + r" \\" + "\n" + r"\midrule" + "\n"
        + "\n".join(lines) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
    macros.append(r"\newcommand{\ResDraws}{%s}" % "{:,}".format(DRAWS))
    (ROOT / "tables" / "residual_scale_numbers.tex").write_text(
        "% Generated by scripts/build_residual_scale_check.py.\n" + "\n".join(macros) + "\n")

    for label, drop in panels:
        for suite in SUITES:
            cells = [v for p, v in sorted(data[suite].items()) if not drop or p not in drop]
            pts = half_range([100.0 * (rep - shp) for _, shp, rep in cells])
            lg = half_range([logit(rep) - logit(shp) for _, shp, rep in cells])
            print("%-26s %-8s points %5.1f (floor %4.1f)   logit %5.2f (floor %4.2f)"
                  % (label, SHOW[suite], pts, floor_for(cells, rng, "points"),
                     lg, floor_for(cells, rng, "logit")))


if __name__ == "__main__":
    main()
