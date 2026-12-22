#!/usr/bin/env python3
"""How far the instruction effects are from one shared offset: the best-offset residual.

    python3 instruction_residuals.py --effects instruction_effects.json --out-dir DIR

The residual of a set of per-configuration changes is half their range, the smallest value a shared
additive offset can leave. It is computed per suite for three panels of the instruction matrix: all
ten configurations, the five that every diagnostic of the paper reaches (pi0, pi0.5, SmolVLA,
SmolVLA+, X-VLA), and the eight without the SmolVLA pair.

Two answers to "a bounded scale cannot share an additive offset anyway", for the first and third
panel. The scale: the same residual on the logit scale, where a shared multiplicative effect on the
odds is an additive offset and the ceiling is gone. The floor: the common-offset model is fitted to
the observed rates, outcomes are simulated from it at the real per-suite instance counts, and the
half-range is recomputed; the median over DRAWS simulations is the residual that sampling noise
alone produces. The two arms are paired on the same instances, so simulating them independently
overstates the floor, and an observed residual above it is above a conservative bound.

Input: instruction_effects.json from paired_counts.py (per configuration and suite: n, the two
rates, delta_pp); rows for the h=10 configurations are ignored. Writes instruction_residuals.json and
instruction_residual_numbers.tex to --out-dir.
"""
import argparse
import json
import math
import os
import random
from pathlib import Path

SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
SHOW = {"libero_object": "Object", "libero_spatial": "Spatial", "libero_goal": "Goal", "libero_10": "Long"}
PAIR = {"smolvla", "smolvla_plus"}
CORE = {"pi0", "pi05", "smolvla", "smolvla_plus", "xvla"}
DRAWS = 2000
SEED = 20260920


def logit(p):
    # Haldane correction, so a cell at exactly 0 or 100 per cent still has a finite log odds.
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def half_range(values):
    return (max(values) - min(values)) / 2


def load(path):
    """{suite: {policy: (n, original rate, repaired rate)}}, the h=10 rows left out."""
    rows = {}
    for r in json.loads(Path(path).read_text()):
        if r["policy"].endswith("_h10"):
            continue
        rows.setdefault(r["suite"], {})[r["policy"]] = (r["n"], r["shipped_pct"] / 100.0, r["repaired_pct"] / 100.0)
    return rows


def binom(n, p, rng):
    """Normal approximation to a binomial count, clamped to the support. n is in the thousands here,
    so the approximation is accurate to well under one count."""
    m = n * p
    s = math.sqrt(max(n * p * (1 - p), 1e-9))
    return min(max(round(rng.gauss(m, s)), 0), n)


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    work = os.environ.get("WORK_ROOT")
    results = os.path.join(work, "results") if work else None
    ap.add_argument("--effects", default=os.path.join(results, "instruction_effects.json") if results else None,
                    required=not results, help="instruction_effects.json from paired_counts.py")
    ap.add_argument("--out-dir", default=results, required=not results, help="output directory (default $WORK_ROOT/results)")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = load(a.effects)

    # The plain residuals, in points, for the three panels.
    panels = [("all", "instruction given", None, None),
              ("core", "instruction given, shared five", None, CORE),
              ("nosmol", "instruction given, without the SmolVLA pair", PAIR, None)]
    residual = {}
    for tag, label, drop, keep in panels:
        residual[tag] = {}
        for suite in SUITES:
            vals = [100.0 * (rep - shp) for p, (n, shp, rep) in sorted(data[suite].items())
                    if (not drop or p not in drop) and (keep is None or p in keep)]
            residual[tag][suite] = {"n_policies": len(vals), "points": half_range(vals)}

    # The scale and floor check for the full panel and the panel without the SmolVLA pair. One random
    # stream, consumed panel by panel and suite by suite, points floor then logit floor.
    rng = random.Random(SEED)
    scale = {}
    for tag, label, drop, keep in [panels[0], panels[2]]:
        scale[tag] = {}
        for suite in SUITES:
            cells = [v for p, v in sorted(data[suite].items()) if not drop or p not in drop]
            pts = half_range([100.0 * (rep - shp) for _, shp, rep in cells])
            lg = half_range([logit(rep) - logit(shp) for _, shp, rep in cells])
            f_pts = floor_for(cells, rng, "points")
            f_lg = floor_for(cells, rng, "logit")
            scale[tag][suite] = {"points": pts, "points_floor": f_pts, "logit": lg, "logit_floor": f_lg}
    ratios = [scale["all"][s]["points"] / scale["nosmol"][s]["points"] for s in SUITES]

    macros = [r"\newcommand{\ResInstrMax}{%.1f}" % max(v["points"] for v in residual["all"].values()),
              r"\newcommand{\ResInstrNoSmolMax}{%.1f}" % max(v["points"] for v in residual["nosmol"].values()),
              r"\newcommand{\ResCoreInstr}{%.1f}" % residual["core"]["libero_object"]["points"]]
    for tag, name in (("all", "All"), ("nosmol", "NoSmol")):
        for suite in SUITES:
            v = scale[tag][suite]
            macros += [r"\newcommand{\Res%s%sPts}{%.1f}" % (name, SHOW[suite], v["points"]),
                       r"\newcommand{\Res%s%sPtsFloor}{%.1f}" % (name, SHOW[suite], v["points_floor"]),
                       r"\newcommand{\Res%s%sLogit}{%.2f}" % (name, SHOW[suite], v["logit"]),
                       r"\newcommand{\Res%s%sLogitFloor}{%.2f}" % (name, SHOW[suite], v["logit_floor"])]
        macros += [r"\newcommand{\Res%sPtsFloorMin}{%.1f}" % (name, min(scale[tag][s]["points_floor"] for s in SUITES)),
                   r"\newcommand{\Res%sPtsFloorMax}{%.1f}" % (name, max(scale[tag][s]["points_floor"] for s in SUITES)),
                   r"\newcommand{\Res%sLogitFloorMin}{%.2f}" % (name, min(scale[tag][s]["logit_floor"] for s in SUITES)),
                   r"\newcommand{\Res%sLogitFloorMax}{%.2f}" % (name, max(scale[tag][s]["logit_floor"] for s in SUITES))]
    macros += [r"\newcommand{\ResRatioMin}{%.1f}" % min(ratios), r"\newcommand{\ResRatioMax}{%.1f}" % max(ratios),
               r"\newcommand{\ResDraws}{%s}" % "{:,}".format(DRAWS)]
    (out / "instruction_residual_numbers.tex").write_text(
        "%% Generated by instruction_residuals.py (%d draws, seed %d).\n" % (DRAWS, SEED) + "\n".join(macros) + "\n")
    (out / "instruction_residuals.json").write_text(json.dumps(
        {"draws": DRAWS, "seed": SEED, "residual_points": residual, "scale_check": scale,
         "ratio_all_over_nosmol": dict(zip(SUITES, ratios))}, indent=1) + "\n")

    for tag, label, drop, keep in panels:
        print("%-46s n=%2d  %s" % (label, max(v["n_policies"] for v in residual[tag].values()),
                                   "  ".join("%5.1f" % residual[tag][s]["points"] for s in SUITES)))
    for tag in ("all", "nosmol"):
        for suite in SUITES:
            v = scale[tag][suite]
            print("%-8s %-8s points %5.1f (floor %4.1f)   logit %5.2f (floor %4.2f)"
                  % (tag, SHOW[suite], v["points"], v["points_floor"], v["logit"], v["logit_floor"]))
    print("ratio all / without the SmolVLA pair: %.1f to %.1f" % (min(ratios), max(ratios)))


if __name__ == "__main__":
    main()
