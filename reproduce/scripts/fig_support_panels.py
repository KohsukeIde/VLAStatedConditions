#!/usr/bin/env python3
"""The support result in one figure: every ranked policy, every LIBERO-Object task.

One small square panel per ranked policy (the reference policy is not drawn). In each panel
there is one marker per LIBERO-Object task (three seeds): success at the shipped initial states on x
against success on the translated cells the reference succeeds from (reference-selected) on y, both
in percent. A task keeps its marker, colour and fill in every panel and in every figure
(plot_style.TASK_COLOR / TASK_MARKER / TASK_FILLED, also used by scripts/fig_adaptation_scatter.py).
The dark circle is the suite mean over the ten tasks, and the dashed line is equal success. No values
are printed in the image.

Task names are the LIBERO-Object tasks in benchmark.get_task() order, as recorded (record-verified,
2026-07-14) in the source project's libero_impl/results/bddl_boxes_snapshot.json; the order is not
alphabetical.

The all-probe-cells scatter is drawn by scripts/fig_support_allcells.py for the appendix, which
imports load_rows, scatter and legend_handles from here.

Input: data/off_support.json. Writes figures/support_panels.pdf (5.5 x 2.0 in, printed size),
figures/support_panels.plotted.json and tables/support_gap_numbers.tex.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
REFERENCE = "VLA-JEPA"
WIDTH, HEIGHT = 5.5, 2.0

TASK_NAMES = ["alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
              "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice"]
# Ten tasks, each needing an identity: the paper-wide task identities from plot_style, five hues x
# (filled, open) with a distinct marker per task, so no two tasks differ by colour alone.
TASK_COLOR, TASK_MARKER, TASK_MS = ps.TASK_COLOR, ps.TASK_MARKER, ps.TASK_MS


def load_rows():
    rows = json.loads((ROOT / "data" / "off_support.json").read_text())
    pts = {}
    for r in rows:
        pts.setdefault(r["policy"], []).append((r["task"], r["bench"], r["stress"], r["field"]))
    for v in pts.values():
        v.sort()
    ranked = [p for p in ps.POLICY_ORDER if p in pts and p != REFERENCE]
    extra = sorted(p for p in pts if p not in ranked and p != REFERENCE)
    if extra:
        raise SystemExit("policies without a colour in plot_style: %s" % extra)
    return pts, ranked


def scatter(ax, pts, ranked, idx, title):
    """All policies in one axes, used by the appendix figure.

    idx 2 = all probe cells (stress), idx 3 = reference-selected cells (field)."""
    ax.plot([0, 1], [0, 1], ls=(0, (3, 2)), color=ps.TEXT, lw=ps.REF_LINE, zorder=1)
    if REFERENCE in pts:
        ax.scatter([r[1] for r in pts[REFERENCE]], [r[idx] for r in pts[REFERENCE]],
                   marker=ps.marker(REFERENCE),
                   s=ps.MARKER ** 2, facecolor="none", edgecolor=ps.POLICY_COLOR[REFERENCE],
                   linewidth=0.7, zorder=2)
    for pol in ranked:
        # the two members of a policy pair share a hue: the first filled, the second open
        filled = ps.POLICY_FILLED[pol]
        ax.scatter([r[1] for r in pts[pol]], [r[idx] for r in pts[pol]], marker=ps.marker(pol),
                   s=ps.MARKER ** 2, facecolor=ps.color(pol) if filled else "white",
                   edgecolor="white" if filled else ps.color(pol),
                   linewidth=0.5 if filled else 0.9, zorder=3)
    ax.set_title(title, loc="left")
    ax.set_xlabel("standard")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.set_xticks([0, 0.5, 1.0]); ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"]); ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_aspect("equal")


def legend_handles(ranked):
    h = [Line2D([], [], ls="", label=ps.label(p), **ps.marker_kw(p, mew_open=0.9)) for p in ranked]
    h.append(Line2D([], [], ls="", marker=ps.marker(REFERENCE), ms=ps.MARKER, mfc="none",
                    mec=ps.POLICY_COLOR[REFERENCE], mew=0.7, label="reference"))
    return h


def policy_panel(ax, rows, pol, first):
    """One policy: a marker per task, the suite mean, equal success dashed. Values in percent."""
    ax.plot([0, 100], [0, 100], ls=(0, (3, 2)), color=ps.TEXT, lw=ps.REF_LINE, zorder=1)
    drawn = {}
    for task, bench, _, field in rows:
        ax.plot([100 * bench], [100 * field], ls="", zorder=3, clip_on=False, **ps.task_kw(task))
        drawn["task%d" % task] = [round(100 * bench, 2), round(100 * field, 2)]
    mb = 100 * sum(r[1] for r in rows) / len(rows)
    mf = 100 * sum(r[3] for r in rows) / len(rows)
    ax.plot([mb], [mf], ls="", marker="o", ms=4.6, mfc=ps.TEXT, mec="white", mew=0.5, zorder=4)
    drawn["suite_mean"] = [round(mb, 2), round(mf, 2)]
    ax.set_xlim(-5, 106); ax.set_ylim(-5, 106)
    ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100])
    ax.set_aspect("equal")
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    if not first:
        ax.tick_params(axis="y", labelleft=False)
    return drawn


def header(fig, ax, text, colour):
    """A tinted label band over the panel, the width of the axes. The band is neutral (BOX_COOL):
    the name identifies the policy, and the task colours below use the policy families."""
    p = ax.get_position()
    h = 0.17 / HEIGHT
    y = p.y1 + 0.05 / HEIGHT
    fig.add_artist(FancyBboxPatch((p.x0, y), p.width, h, boxstyle="round,pad=0,rounding_size=0.01",
                                  transform=fig.transFigure, facecolor=colour,
                                  edgecolor="none"))
    # Normal weight: mathtext cannot embolden the pi of pi0 and pi0.5, and the names should match.
    fig.text(p.x0 + p.width / 2, y + h / 2, text, ha="center", va="center", fontsize=9)


def main():
    ps.apply()
    pts, ranked = load_rows()
    panels = ranked

    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    # Inches: 0.5 at left for the shared y label and ticks, square panels 0.1 apart, 0.3 under
    # the panels for ticks and x label, and the legend box under that.
    left, gap, bottom = 0.5, 0.1, 0.72
    side = (WIDTH - 0.1 - left - gap * (len(panels) - 1)) / len(panels)
    drawn = {}
    for j, pol in enumerate(panels):
        ax = fig.add_axes([(left + j * (side + gap)) / WIDTH, bottom / HEIGHT, side / WIDTH,
                           side / HEIGHT])
        drawn[pol] = policy_panel(ax, pts[pol], pol, j == 0)
        header(fig, ax, ps.label(pol), ps.BOX_COOL)
        if j == 0:
            ax.set_ylabel("reference-selected\nsuccess (%)", labelpad=1, linespacing=1.0)
    fig.text((left + (len(panels) * (side + gap) - gap) / 2) / WIDTH, (bottom - 0.3) / HEIGHT,
             "standard success (%)", ha="center", va="center", fontsize=8.5)

    th = [Line2D([], [], ls="", label="%d %s" % (k, TASK_NAMES[k]),
                 **ps.task_kw(k, ms=TASK_MS[TASK_MARKER[k]] + 0.4))
          for k in range(len(TASK_NAMES))]
    th += [Line2D([], [], ls="", marker="o", ms=5.0, mfc=ps.TEXT, mec="white", mew=0.5,
                  label="suite mean"),
           Line2D([], [], ls=(0, (3, 2)), color=ps.TEXT, lw=ps.REF_LINE, label="equal success")]
    lg = fig.legend(handles=th, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0),
                    frameon=True, fancybox=True, edgecolor=ps.BOX_EDGE, framealpha=1.0,
                    handletextpad=0.15, columnspacing=0.7, labelspacing=0.3, handlelength=1.2,
                    borderpad=0.35, borderaxespad=0.0)
    lg.get_frame().set_linewidth(0.5)

    out = ROOT / "figures" / "support_panels.pdf"
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(out)                       # the printed size, not a tight crop
    (ROOT / "figures" / "support_panels.plotted.json").write_text(json.dumps(
        {"unit": "percent", "axes": ["standard", "reference-selected"], "panels": drawn},
        indent=1, sort_keys=True) + "\n")
    n = sum(len(v) for k, v in pts.items() if k != REFERENCE)
    below = sum(1 for k, v in pts.items() if k != REFERENCE for _, b, _, f in v if f < b)
    print("ranked rows %d, below equal success %d" % (n, below))
    print("wrote %s" % out.name)

    # The two measures have different ranges, and the text printed one range for both. They are
    # generated separately here so the sentence cannot say they coincide again.
    field = [b - f for k, v in pts.items() if k != REFERENCE for _, b, _, f in v]
    allc = [b - s for k, v in pts.items() if k != REFERENCE for _, b, s, _ in v]
    if min(field) <= 0 or min(allc) <= 0:
        raise SystemExit("a ranked row does not score lower off support; the sentence is wrong")
    lines = [r"\newcommand{\SupRankedRows}{%d}" % n,
             # Percentage points, the unit the whole results section uses .
             r"\newcommand{\SupGapFieldMin}{%.0f}" % (100 * min(field)),
             r"\newcommand{\SupGapFieldMax}{%.0f}" % (100 * max(field)),
             r"\newcommand{\SupGapAllMin}{%.0f}" % (100 * min(allc)),
             r"\newcommand{\SupGapAllMax}{%.0f}" % (100 * max(allc))]
    (ROOT / "tables" / "support_gap_numbers.tex").write_text(
        "% Generated by scripts/fig_support_panels.py.\n" + "\n".join(lines) + "\n")
    print("field gap %.2f-%.2f, all-cell gap %.2f-%.2f"
          % (min(field), max(field), min(allc), max(allc)))


if __name__ == "__main__":
    main()
