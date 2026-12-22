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
0.75 over its 60 episodes. With --horizon-support, the point estimates are checked against that
record (the one Table 2 is built from) before any interval is written.

Inputs: the pinned episode files (--episodes, one or more .jsonl.gz); the default-horizon episodes
are the records with part state_default and the h=10 episodes those with part state_h10.
Writes the intervals (--out-json) and, with --out-tex, the macro fragment.
"""
import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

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
        with gzip.open(f, "rt") as fh:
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


def compute(episode_files, table=None):
    default = load(episode_files, "state_default")
    h10 = load(episode_files, "state_h10")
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

    out, lines = {}, []
    for m in ORDER:
        b0, f0 = gap(default, m)
        b1, f1 = gap(h10, m)
        if table is not None:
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
    record = {"rule": "paired bootstrap over initial states within tasks, one draw for both horizons and all "
                      "conditions, %d draws, seed %d, 95%% percentile" % (DRAWS, SEED),
              "kept_conditions": {str(t): [list(c) for c in keep[t]] for t in tasks},
              "models": out}
    return record, lines


def signed(v):
    return "$%s%.1f$" % ("-" if v < 0 else "+", abs(v))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, nargs="+", required=True,
                    help="pinned episode files (.jsonl.gz) holding the state_default and state_h10 parts")
    ap.add_argument("--horizon-support", type=Path, default=None,
                    help="horizon_support.json whose point estimates the episodes must reproduce")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-tex", type=Path, default=None, help="macro fragment to write")
    args = ap.parse_args(argv)
    table = json.loads(args.horizon_support.read_text()) if args.horizon_support else None
    record, lines = compute(args.episodes, table)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(record, indent=1))
    if args.out_tex is not None:
        args.out_tex.parent.mkdir(parents=True, exist_ok=True)
        args.out_tex.write_text(
            "% Generated by build_gap_change_intervals.py from the pinned episodes (state_default, state_h10).\n"
            + "\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
