#!/usr/bin/env python3
"""How precisely is the change in the state gap from the default horizon to ten actions measured?

Table 2 gives, for each ranked model, the gap between the standard score B and reference-selected
success F at its default horizon and at h=10. Section 4.3 reads the difference of the two gaps,
I = (B_10 - F_10) - (B_default - F_default), as the part of the gap that execution closes. Both
horizons run every condition of a task from the same 20 initial states with three seeds, so the
bootstrap resamples initial states within each task and applies one draw to both horizons, the
standard condition and every translated condition, which pairs every difference (Appendix A.2:
2,000 draws, seed 20260925, 95% percentile interval). Tasks keep equal weight.

The kept conditions are the reference's own: VLA-JEPA at its default horizon, mean success at least
0.75 over its 60 episodes. The point estimates are checked against data/horizon_support.json, which
Table 2 is built from, before any interval is written.

Inputs: data/pinned/C2_pinned_episodes.jsonl.gz (default horizon, the five ranked models and the
reference), data/pinned/C3_pinned_episodes.jsonl.gz and data/pinned/BREADTH_h10_pinned_episodes.jsonl.gz
(h=10). Writes data/gap_change_intervals.json and tables/gap_change_numbers.tex.
"""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
PINNED = ROOT / "data" / "pinned"
NAME = {"pi05_libero_ckpt": "pi0.5", "pi05": "pi0.5", "pi0_official_ckpt": "pi0",
        "smolvla_official_ckpt": "SmolVLA", "smolvlap_official_ckpt": "SmolVLA+",
        "vjepa": "VLA-JEPA", "vlajepa_official_ckpt": "VLA-JEPA", "ckpts/xvla": "X-VLA"}
ORDER = ["pi0", "pi0.5", "SmolVLA", "SmolVLA+", "X-VLA"]
MACRO = {"pi0": "PiZero", "pi0.5": "PiFive", "SmolVLA": "Smol", "SmolVLA+": "SmolPlus", "X-VLA": "Xvla"}
TAU = 0.75
STANDARD = (0.0, 0.0)
STATES, SEEDS, DRAWS, SEED = 20, 3, 2000, 20260925


def load(files, part):
    """succ[(model, task, cell)] -> array[20 states] of successes summed over the three seeds."""
    succ = defaultdict(lambda: np.zeros(STATES))
    count = defaultdict(lambda: np.zeros(STATES))
    for f in files:
        with gzip.open(PINNED / f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if r["part"] != part:
                    continue
                key = (NAME[r["policy"]], int(r["task"]), (round(float(r["dx"]), 4), round(float(r["dy"]), 4)))
                succ[key][int(r["bank_state"])] += bool(r["success"])
                count[key][int(r["bank_state"])] += 1
    for key, c in count.items():
        if not (c == SEEDS).all():
            raise SystemExit("%s does not have %d seeds on every state" % (key, SEEDS))
    return dict(succ)


def main():
    default = load(["C2_pinned_episodes.jsonl.gz"], "state_default")
    h10 = load(["C3_pinned_episodes.jsonl.gz", "BREADTH_h10_pinned_episodes.jsonl.gz"], "state_h10")
    tasks = sorted({t for (_, t, _) in default})
    keep = {t: sorted(c for (m, tt, c) in default
                      if m == "VLA-JEPA" and tt == t and c != STANDARD
                      and default[(m, t, c)].sum() / (STATES * SEEDS) >= TAU)
            for t in tasks}
    if any(not k for k in keep.values()):
        raise SystemExit("a task keeps no condition; Table 2 averages all ten")

    rng = np.random.default_rng(SEED)
    idx = {t: rng.integers(0, STATES, size=(DRAWS, STATES)) for t in tasks}

    def gap(data, model, draw=None):
        """Suite B - F with tasks weighted equally; draw=None is the point estimate."""
        b = f = 0.0
        for t in tasks:
            pick = (lambda a: a) if draw is None else (lambda a, t=t: a[idx[t]].sum(axis=1) / (STATES * SEEDS))
            if draw is None:
                bt = data[(model, t, STANDARD)].sum() / (STATES * SEEDS)
                ft = np.mean([data[(model, t, c)].sum() / (STATES * SEEDS) for c in keep[t]])
            else:
                bt = pick(data[(model, t, STANDARD)])
                ft = np.mean([pick(data[(model, t, c)]) for c in keep[t]], axis=0)
            b = b + bt
            f = f + ft
        return b / len(tasks), f / len(tasks)

    table = json.loads((ROOT / "data" / "horizon_support.json").read_text())
    out, lines = {}, []
    for m in ORDER:
        b0, f0 = gap(default, m)
        b1, f1 = gap(h10, m)
        s = table[m]["summary"]
        for mine, theirs, what in [(b0, s["bench50"], "B default"), (f0, s["field50"], "F default"),
                                   (b1, s["bench10"], "B h10"), (f1, s["field10"], "F h10")]:
            if abs(mine - theirs) > 6e-4:
                raise SystemExit("%s %s: episodes give %.4f, Table 2 has %.4f" % (m, what, mine, theirs))
        point = (b1 - f1) - (b0 - f0)
        bb0, ff0 = gap(default, m, draw=True)
        bb1, ff1 = gap(h10, m, draw=True)
        dist = (bb1 - ff1) - (bb0 - ff0)
        dfield = ff1 - ff0
        lo, hi = np.percentile(dist, [2.5, 97.5])
        flo, fhi = np.percentile(dfield, [2.5, 97.5])
        out[m] = {"gap_change": point, "ci95": [lo, hi], "field_change": f1 - f0, "field_change_ci95": [flo, fhi]}
        k = MACRO[m]
        lines += [r"\newcommand{\GapChg%s}{%s}" % (k, signed(100 * point)),
                  r"\newcommand{\GapChg%sLo}{%s}" % (k, signed(100 * lo)),
                  r"\newcommand{\GapChg%sHi}{%s}" % (k, signed(100 * hi)),
                  r"\newcommand{\FieldChg%sLo}{%s}" % (k, signed(100 * flo)),
                  r"\newcommand{\FieldChg%sHi}{%s}" % (k, signed(100 * fhi))]
        print("%-8s gap change %+6.1f [%+6.1f, %+6.1f]   F change %+6.1f [%+6.1f, %+6.1f]"
              % (m, 100 * point, 100 * lo, 100 * hi, 100 * (f1 - f0), 100 * flo, 100 * fhi))
    resolved = [m for m in ORDER if out[m]["ci95"][0] > 0 or out[m]["ci95"][1] < 0]
    lines.append(r"\newcommand{\GapChgResolved}{%d}" % len(resolved))
    (ROOT / "data" / "gap_change_intervals.json").write_text(json.dumps(
        {"rule": "paired bootstrap over initial states within tasks, one draw for both horizons and all "
                 "conditions, %d draws, seed %d, 95%% percentile" % (DRAWS, SEED),
         "kept_conditions": {str(t): [list(c) for c in keep[t]] for t in tasks},
         "models": out}, indent=1))
    (ROOT / "tables" / "gap_change_numbers.tex").write_text(
        "% Generated by scripts/build_gap_change_intervals.py from data/pinned (C2, C3, BREADTH h=10).\n"
        + "\n".join(lines) + "\n")


def signed(v):
    return "$%s%.1f$" % ("-" if v < 0 else "+", abs(v))


if __name__ == "__main__":
    main()
