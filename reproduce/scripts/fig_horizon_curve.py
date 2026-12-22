#!/usr/bin/env python3
"""Standard LIBERO success against the number of actions executed between observations.

The two-endpoint comparison says the executed horizon moves policies by different amounts and in
different directions. It cannot say whether the curves cross, which is the difference between a
protocol choice that reorders policies and one that shifts them. This measures the same policies on
a grid fixed before any cell ran, h in {5, 10, 25, 50}, so the question is answered by where the
lines go and not by which endpoints were picked.

A policy cannot execute more actions than it predicts in one call, so the grid is bounded by each
release's chunk: 50 for the five that ship 50, 30 for X-VLA. Each policy's own released setting is
drawn filled, which is the point a published number corresponds to.

Input: data/horizon_curve.json, one record per (policy, suite, horizon) at 500 episodes.
Writes figures/horizon_curve.pdf.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402  (colours only; fonts stay as drawn)

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
SN = {"libero_object": "Object", "libero_spatial": "Spatial", "libero_goal": "Goal",
      "libero_10": "Long"}
SHOW = {"pi0": r"$\pi_0$", "pi05": r"$\pi_{0.5}$", "smolvla": "SmolVLA",
        "smolvla_plus": "SmolVLA-LP", "evo1": "EVO-1", "xvla": "X-VLA"}
DEFAULT_H = {"pi0": 50, "pi05": 50, "smolvla": 50, "smolvla_plus": 50, "evo1": 50, "xvla": 30}
COLOR = {k: ps.POLICY_COLOR[v] for k, v in (("pi0", "pi0"), ("pi05", "pi0.5"), ("smolvla", "SmolVLA"),
         ("smolvla_plus", "SmolVLA+"), ("evo1", "EVO-1"), ("xvla", "X-VLA"))}
# The two members of a policy pair share a hue and differ by line style (solid, dashed).
LS = {k: ps.linestyle(v) for k, v in (("pi0", "pi0"), ("pi05", "pi0.5"), ("smolvla", "SmolVLA"),
      ("smolvla_plus", "SmolVLA+"), ("evo1", "EVO-1"), ("xvla", "X-VLA"))}
GRID = [5, 10, 25, 30, 50]


def main():
    rows = json.loads((ROOT / "data" / "horizon_curve.json").read_text())
    by = defaultdict(dict)
    for r in rows:
        by[(r["policy"], r["suite"])][int(r["horizon"])] = r["success_pct"]

    # The axis is the horizon itself, on a log scale, not the position of a grid value in a list.
    # Drawn categorically, a policy measured at 25 and 50 has its segment pass straight over the
    # tick at 30, which is a horizon it never ran and cannot run, and a reader can take a value off
    # it. On a real axis that segment is just long.
    # Two by two, drawn at the width it is placed at, so it can sit beside the suffix curve in
    # one row. Four panels in a line become ribbon-thin at half the text width.
    fig, axgrid = plt.subplots(2, 2, figsize=(2.75, 2.45), sharey=True, sharex=True)
    axes = [axgrid[0][0], axgrid[0][1], axgrid[1][0], axgrid[1][1]]
    drawn = set()
    for ax, suite in zip(axes, SUITES):
        for pol in SHOW:
            pts = by.get((pol, suite), {})
            hs = sorted(h for h in pts if h in GRID)
            if len(hs) < 2:
                continue
            drawn.add(pol)
            ax.plot(hs, [pts[h] for h in hs], ls=LS[pol], lw=1.1, color=COLOR[pol], zorder=2)
            for h in hs:
                own = h == DEFAULT_H[pol]
                ax.plot(h, pts[h], "o", ms=4.6 if own else 2.8,
                        color=COLOR[pol], mfc=COLOR[pol] if own else "white",
                        mew=0.9, zorder=3)
        ax.set_title(SN[suite], fontsize=7.0, pad=1.5)
        ax.set_xscale("log")
        ax.set_xticks(GRID)
        # 25 and 30 sit close together on a log axis and only X-VLA runs at 30, so its tick label is
        # written a line lower rather than crowded beside the others.
        ax.set_xticklabels(["5", "10", "25", "", "50"], fontsize=6.0)
        ax.set_xticks([], minor=True)
        # The 30 tick stays drawn and unlabelled. Writing it a line lower put it on top of the
        # axis label at the printed width, and only X-VLA runs there, where its own filled marker
        # already says so.
        ax.set_xlim(4.2, 60)
        ax.tick_params(axis="y", labelsize=6.2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axgrid[0][0].set_ylabel("success (%)", fontsize=7.0)
    axgrid[1][0].set_ylabel("success (%)", fontsize=7.0)
    # The axis is named once, under the middle of the row, and what the filled marker means goes in
    # the caption rather than into the drawing.
    fig.suptitle("%d policies whose route accepts the grid" % len(drawn), fontsize=7.2, y=1.02)
    fig.supxlabel("actions executed between observations", fontsize=7.0, y=0.005)
    handles = [plt.Line2D([], [], color=COLOR[p], ls=LS[p], lw=1.4, label=SHOW[p])
               for p in SHOW if p in drawn]
    fig.legend(handles=handles, fontsize=5.8, loc="lower center", frameon=False, ncol=6,
               handlelength=0.9, handletextpad=0.25, columnspacing=0.6,
               bbox_to_anchor=(0.55, -0.055))
    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(wspace=0.10, hspace=0.30, bottom=0.20)
    out = ROOT / "figures" / "horizon_curve.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)

    # A crossing is the whole point, so it is counted rather than left to the eye.
    crossings = 0
    for suite in SUITES:
        pols = [p for p in SHOW if len(by.get((p, suite), {})) >= 2]
        for i, a in enumerate(pols):
            for b in pols[i + 1:]:
                shared = sorted(set(by[(a, suite)]) & set(by[(b, suite)]))
                signs = {1 if by[(a, suite)][h] > by[(b, suite)][h] else -1 for h in shared}
                if len(signs) > 1:
                    crossings += 1
    print("policies drawn: %d, suites: %d, pairs that change order along the grid: %d"
          % (len(drawn), len(SUITES), crossings))
    print("wrote %s" % out.name)


if __name__ == "__main__":
    main()
