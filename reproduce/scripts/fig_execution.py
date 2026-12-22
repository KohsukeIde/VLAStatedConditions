#!/usr/bin/env python3
"""What the executed horizon does, in one full-width figure of two blocks.

(a) Standard LIBERO: the change in success from each model's own default when it executes 5, 10 or
    25 actions between observations, one small panel per model and one line per suite. The scale is
    the change in points, shared by all six panels, rather than success on 0 to 1: every model sits
    near the top of that scale, so the suites overlapped and the responses, which are what Section
    4.3 compares, were a few millimetres tall (owner, 2026-09-25). The zero line is the default.
(b) LIBERO-Object state study: for each ranked model, one bar at its default and one at h = 10,
    each running from reference-selected success F (left end) to the standard score B (right end),
    so the bar's length is the gap and its change is how much of the gap execution closes. The
    earlier version drew one arrow per quantity from default to h = 10, and the short arrows of B
    were hard to read (owner, 2026-09-25). The gap is printed at the right of each bar.

The figure is drawn at the full text width and placed unscaled (width=\\linewidth), at the height
the earlier 0.8-scaled version occupied, so the page layout does not move.

Input: data/horizon_curve.json, data/horizon_support.json.
Writes figures/execution.pdf and figures/execution.plotted.json (what was drawn, for the tests).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
from fig_horizon_curve import DEFAULT_H, SN, SUITES  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from apptbl_common import exact3  # noqa: E402

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
# Record keys of data/horizon_curve.json to the shared policy names, in Table 1 order.
CURVE = {"pi0": "pi0", "pi05": "pi0.5", "smolvla": "SmolVLA", "smolvla_plus": "SmolVLA+",
         "evo1": "EVO-1", "xvla": "X-VLA"}
SUPPORT_KEY = {v: k for k, v in CURVE.items()}
SUITE_COLOR = ps.SUITE_COLOR
SUITE_MARKER = ps.SUITE_MARKER
HORIZONS = [5, 10, 25]
W, H = ps.TEXT_WIDTH, 2.56
MS = 3.4
TITLE_FS = 8
YLIM, YTICKS = (-36, 28), [-30, -15, 0, 15]
# (b): the default bar is the neutral "before", the h = 10 bar the accent (the change revealed).
BAR = {"default": ps.LIGHT, "h10": ps.ACCENT}
BAR_EDGE = {"default": ps.GREY, "h10": ps.ACCENT_DARK}
BOLD = {"pi0": r"$\mathbf{\pi}_\mathbf{0}$", "pi0.5": r"$\mathbf{\pi}_\mathbf{0.5}$"}

# Vertical layout in inches, shared by both blocks.
HEAD = H - 0.02                 # block headings
TOP = 2.21                      # upper edge of the top row of axes
PH, ROW_GAP = 0.71, 0.19        # panel height in (a), and the space for the next row's title
BOTTOM = TOP - 2 * PH - ROW_GAP  # lower edge of the bottom row of axes
LEG_Y = 0.10                    # legend row


def bold(policy):
    return BOLD.get(policy, ps.label(policy))


def ax_in(fig, left, bottom, width, height):
    return fig.add_axes([left / W, bottom / H, width / W, height / H])


def block_a(fig, plotted):
    rows = json.loads((ROOT / "data" / "horizon_curve.json").read_text())
    by = defaultdict(dict)
    for r in rows:
        by[(r["policy"], r["suite"])][int(r["horizon"])] = r["success_pct"]

    left, pw, gx = 0.40, 0.86, 0.10
    for i, (key, pol) in enumerate(CURVE.items()):
        row, col = divmod(i, 3)
        bottom = TOP - PH - row * (PH + ROW_GAP)
        ax = ax_in(fig, left + col * (pw + gx), bottom, pw, PH)
        d = DEFAULT_H[key]
        plotted["a_success_pct"][pol] = {"default_h": d, "success_pct": {}}
        plotted["a_change_pp"][pol] = {"default_h": d, "change_pp": {}}
        ax.axhline(0, color=ps.TEXT, lw=0.7, zorder=1)
        for suite in SUITES:
            pts = by.get((key, suite), {})
            if d not in pts:
                continue
            plotted["a_success_pct"][pol]["success_pct"][suite] = {str(h): pts[h] for h in sorted(pts)}
            hs = [h for h in HORIZONS if h in pts]
            delta = [pts[h] - pts[d] for h in hs]
            plotted["a_change_pp"][pol]["change_pp"][suite] = {str(h): round(v, 1) for h, v in zip(hs, delta)}
            c, mk = SUITE_COLOR[suite], SUITE_MARKER[suite]
            xs = [HORIZONS.index(h) for h in hs]
            ax.plot(xs, delta, "-", color=c, lw=1.0, zorder=2)
            ax.plot(xs, delta, mk, ms=MS, mfc=c, mec="white", mew=0.35, zorder=3, clip_on=False)
        ax.set_xlim(-0.3, len(HORIZONS) - 0.7)
        ax.set_xticks(range(len(HORIZONS)))
        ax.set_xticklabels([str(h) for h in HORIZONS] if row == 1 else [])
        ax.set_ylim(*YLIM)
        ax.set_yticks(YTICKS)
        ax.set_yticklabels(["%+d" % t if t else "0" for t in YTICKS] if col == 0 else [])
        ax.tick_params(axis="both", pad=1.5)
        ax.set_title("", pad=0)
        ax.text(0.5, 1.03, bold(pol), transform=ax.transAxes, ha="center", va="bottom",
                fontsize=TITLE_FS, fontweight="bold")
    mid = (TOP + BOTTOM) / 2
    fig.text(0.03 / W, mid / H, "change from default (pp)", rotation=90,
             ha="left", va="center", fontsize=8)
    fig.text((left + 1.5 * pw + gx) / W, (BOTTOM - 0.25) / H, "actions executed, $h$",
             ha="center", va="center", fontsize=8)
    fig.text(0.02 / W, HEAD / H, "(a) Change from the default $h$ (50; X-VLA 30)",
             ha="left", va="top", fontsize=9, fontweight="bold")
    handles = [plt.Line2D([], [], color=SUITE_COLOR[s], lw=1.0, marker=SUITE_MARKER[s], ms=MS,
                          mfc=SUITE_COLOR[s], mec="white", mew=0.35, label=SN[s]) for s in SUITES]
    fig.legend(handles=handles, loc="center", ncol=4, bbox_to_anchor=((left + 1.5 * pw + gx) / W, LEG_Y / H),
               handlelength=1.6, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.0,
               frameon=False, fontsize=7.5)


def block_b(fig, plotted):
    gaps = json.loads((ROOT / "data" / "horizon_support.json").read_text())
    summ = {k: v["summary"] for k, v in gaps.items() if k != "excluded_tasks"}
    order = [p for p in ps.POLICY_ORDER if p in summ] + [p for p in summ if p not in ps.POLICY_ORDER]
    x0, ax_w = 4.30, 0.87
    ax = ax_in(fig, x0, BOTTOM, ax_w, TOP - BOTTOM)
    n = len(order)
    pitch, inner = 1.0, 0.36        # model spacing, and the offset of each bar from the model centre
    to_ax = ax.get_yaxis_transform()
    for i, pol in enumerate(order):
        s = summ[pol]
        y = (n - 1 - i) * pitch
        d = DEFAULT_H[SUPPORT_KEY[pol]]
        plotted["b_success"][pol] = {k: s[k] for k in ("bench50", "bench10", "field50", "field10")}
        plotted["b_success"][pol]["default_h"] = d
        for yy, f, b, tag, lab in ((y + inner / 2 + 0.02, s["field50"], s["bench50"], "default", "%d" % d),
                                   (y - inner / 2 - 0.02, s["field10"], s["bench10"], "h10", "10")):
            f, b = 100 * f, 100 * b
            ax.plot([f, b], [yy, yy], color=BAR[tag], lw=4.2, solid_capstyle="butt", zorder=2)
            ax.plot(f, yy, "o", ms=3.6, mfc="white", mec=BAR_EDGE[tag], mew=0.9, zorder=3, clip_on=False)
            ax.plot(b, yy, "s", ms=3.2, mfc=BAR_EDGE[tag], mec=BAR_EDGE[tag], mew=0.5, zorder=3, clip_on=False)
            ax.text(-0.04, yy, lab, ha="right", va="center", fontsize=7,
                    color=ps.TEXT, transform=to_ax)
            # Rounded as Table 2 rounds it: the fraction to three places, then percent.
            gap = 100.0 * exact3(((b - f) / 100.0))
            plotted["b_gap_pct"].setdefault(pol, {})[tag] = gap
            ax.text(1.04, yy, "%.1f" % gap, ha="left", va="center", fontsize=7,
                    color=BAR_EDGE[tag] if tag == "h10" else ps.TEXT, transform=to_ax)
        ax.text(-0.23, y, bold(pol), ha="right", va="center", fontsize=8, fontweight="bold",
                transform=to_ax)
        if i:
            ax.plot([-0.72, 1.28], [y + pitch / 2] * 2, color=ps.GRID, lw=0.6, transform=to_ax,
                    clip_on=False, zorder=0)
    for xx, txt, ha in ((1.04, "gap", "left"), (-0.04, "$h$", "right")):
        ax.text(xx, (n - 1) * pitch + 0.55, txt, ha=ha, va="bottom", fontsize=7,
                color=ps.SUBTEXT, transform=to_ax)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.55, (n - 1) * pitch + 0.55)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", pad=1.5)
    ax.set_xlabel("success on LIBERO-Object (%)", labelpad=2, fontsize=8)
    fig.text(3.36 / W, HEAD / H, "(b) Gap $B-F_{\\mathrm{ref}}$, default $h$ and $h$ = 10",
             ha="left", va="top", fontsize=9, fontweight="bold")
    # The rows say which bar is which horizon (the h column), so the legend names only the ends.
    handles = [plt.Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=ps.INK, mew=0.9,
                          label=r"$F_{\mathrm{ref}}$: reference-selected"),
               plt.Line2D([], [], ls="", marker="s", ms=3.2, mfc=ps.INK, mec=ps.INK,
                          label="B: standard score")]
    fig.legend(handles=handles, loc="center", ncol=2, bbox_to_anchor=((x0 + ax_w / 2 - 0.38) / W, LEG_Y / H),
               handlelength=0.8, handletextpad=0.35, columnspacing=1.0, borderaxespad=0.0,
               frameon=False, fontsize=7.5)


def main():
    ps.apply()
    fig = plt.figure(figsize=(W, H))
    plotted = {"a_success_pct": {}, "a_change_pp": {}, "b_success": {}, "b_gap_pct": {}}
    block_a(fig, plotted)
    block_b(fig, plotted)
    fig.add_artist(plt.Line2D([3.30 / W, 3.30 / W], [0.04 / H, (H - 0.04) / H], color=ps.BOX_EDGE,
                              lw=0.6))
    out = ROOT / "figures" / "execution.pdf"
    # Saved at the drawn size: the figure is placed at full text width and never scaled.
    plt.rcParams["savefig.bbox"] = "standard"
    fig.savefig(out)
    (ROOT / "figures" / "execution.plotted.json").write_text(
        json.dumps(plotted, indent=1, sort_keys=True) + "\n")
    print("wrote %s at %.2f x %.2f in" % (out.name, *fig.get_size_inches()))


if __name__ == "__main__":
    main()
