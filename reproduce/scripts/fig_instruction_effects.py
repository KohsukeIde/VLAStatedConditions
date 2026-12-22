#!/usr/bin/env python3
"""Instruction repair effects: a heatmap sized to sit beside the paragraph that reads it.

Rows = the ten policies in plot_style.POLICY_ORDER, columns = the four suites, cell = repaired minus
original instruction success, in points, from data/instruction_effects.json and
data/oft_author_update.json, looked up exactly as build_assets.py does for the instruction matrix.

Owner correction 2026-09-24: the diverging map centred at 0 spent half its range (the orange side)
on values that never occur, because every effect lies between -1.7 and +51.7 points. The map is now
one-sided, in the paper's blue (plot_style.sequential_blue_cmap, the blue of Figure 1 and the
takeaway boxes), from 0 to VMAX; the few small negative effects take the 0 colour and the colour bar marks
that with its lower extension. Cell text is white on dark cells and ink on light ones, decided by
the cell's luminance. The outline that marked the confirmation's reruns and the prompt-repair strip
are gone: the outline carried no meaning a reader could use in the figure, and the example
instruction is quoted in the text beside it. The confirmation values stay in the plotted json.

Writes figures/instruction_effects.pdf and figures/instruction_effects.plotted.json, the second so a
test can hold the drawing to the records without parsing a PDF.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
DATA = ROOT / "data"
SUITES = [("libero_object", "Object"), ("libero_spatial", "Spatial"),
          ("libero_goal", "Goal"), ("libero_10", "Long")]
# plot_style names -> record keys used in data/*.json (build_assets.POLICIES).
KEY = {"pi0": "pi0", "pi0.5": "pi05", "SmolVLA": "smolvla", "SmolVLA+": "smolvla_plus",
       "EVO-1": "evo1", "X-VLA": "xvla", "MolmoAct2": "molmoact2", "VLA-JEPA": "vlajepa",
       "OpenVLA-OFT": "oft", "OpenVLA-OFT+": "oftplus"}
CONFIRM_H = 50
VMAX = 55.0               # upper colour limit, points; every cell must fall below it
# The paper's blue (Figure 1, the takeaway boxes) as a one-sided scale: 0 -> near white, 55 -> dark blue.
CMAP = ps.sequential_blue_cmap()


def relative_luminance(rgba):
    """WCAG relative luminance of an sRGB colour."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def prefers_white(rgba):
    """White text when it has the higher WCAG contrast ratio on this cell, ink otherwise."""
    lum = relative_luminance(rgba)
    return (1.05 / (lum + 0.05)) > ((lum + 0.05) / 0.05)


def luma(rgba):
    r, g, b = rgba[:3]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def load(name):
    return json.loads((DATA / name).read_text())


def records():
    """{suite label: {policy: {"full": delta_pp, "confirm": [mean, lo, hi] or None}}}."""
    lookup = {(r["policy"], r["suite"]): r
              for r in load("instruction_effects.json") + load("oft_author_update.json")}
    pooled = load("pairedrng_analysis.json")["pooled"]
    out = {}
    for s, sn in SUITES:
        out[sn] = {}
        for p in ps.POLICY_ORDER:
            k = KEY[p]
            c = pooled.get("%s|%d|%s" % (k, CONFIRM_H, s))
            out[sn][p] = {"full": lookup[k, s]["delta_pp"],
                          "confirm": None if c is None else [c[0], c[2], c[3]]}
    return out


def num(v, signed=False):
    """One decimal with a true minus sign."""
    s = ("%+.1f" if signed else "%.1f") % v
    return s.replace("-", "\u2212")


def main():
    ps.apply()
    plt.rcParams["axes.grid"] = False
    data = records()
    pols = ps.POLICY_ORDER
    n, m = len(pols), len(SUITES)

    # 1.85 in tall (was 2.5, then 2.0): same fonts, shorter rows, so the wrap fits beside the repair result
    # without leaving a void (2026-09-26).
    fig = plt.figure(figsize=(0.5 * ps.TEXT_WIDTH, 1.85))
    ax = fig.add_axes([0.315, 0.03, 0.485, 0.88])  # 09-26: room for "OpenVLA-OFT-LP"
    cax = fig.add_axes([0.83, 0.03, 0.035, 0.88])
    norm = Normalize(vmin=0.0, vmax=VMAX)
    grid = [[data[sn][p]["full"] for _, sn in SUITES] for p in pols]
    im = ax.imshow(grid, cmap=CMAP, norm=norm, aspect="auto",
                   extent=(-0.5, m - 0.5, n - 0.5, -0.5))
    for j in range(1, m):
        ax.axvline(j - 0.5, color="white", lw=1.0)
    for i in range(1, n):
        ax.axhline(i - 0.5, color="white", lw=1.0)
    for i, p in enumerate(pols):
        for j, (_, sn) in enumerate(SUITES):
            v = data[sn][p]["full"]
            tc = "white" if prefers_white(CMAP(norm(v))) else ps.TEXT
            ax.text(j, i, num(v), ha="center", va="center", fontsize=7, color=tc)
    ax.set_xticks(range(m))
    ax.set_xticklabels([sn for _, sn in SUITES], fontsize=7)
    ax.xaxis.tick_top()
    ax.set_yticks(range(n))
    ax.set_yticklabels([ps.label(p) for p in pols], fontsize=7)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)

    cb = fig.colorbar(im, cax=cax, ticks=[0, 25, 50], extend="min", extendfrac=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=2, width=0.5)
    cb.ax.set_yticklabels(["0", "+25", "+50"])
    cb.set_label("repaired minus original (points)", fontsize=6.5, labelpad=2)

    out = ROOT / "figures" / "instruction_effects.pdf"
    plt.rcParams["savefig.bbox"] = "standard"
    fig.savefig(out, metadata={"Creator": None, "Producer": None, "CreationDate": None})

    (ROOT / "figures" / "instruction_effects.plotted.json").write_text(json.dumps(
        {sn: {p: {"full": round(v["full"], 4),
                  "confirm": None if v["confirm"] is None else [round(x, 4) for x in v["confirm"]]}
              for p, v in rows.items()} for sn, rows in data.items()},
        indent=1, sort_keys=True) + "\n")
    vals = [v["full"] for r in data.values() for v in r.values()]
    assert max(vals) < VMAX, "a cell falls above the colour range"
    assert min(vals) > -5.0, "a negative effect is too large to share the 0 colour; widen the map"
    n_conf = sum(v["confirm"] is not None for r in data.values() for v in r.values())
    print("wrote %s; full-suite effects %.1f to %.1f, %d confirmed cells kept in the json"
          % (out.name, min(vals), max(vals), n_conf))


if __name__ == "__main__":
    main()
