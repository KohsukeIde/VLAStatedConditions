#!/usr/bin/env python3
"""What the support result looks like, on one task, in pictures.

The quantitative figure shows fifty policy-task rows below equal success. This one shows a single
LIBERO-Object task at two initial states and answers the question a reader asks of that figure:
when a policy fails off support, is the state simply harder?

Three rollouts of the same task. X-VLA from the standard initial state, which it solves in 20 of 20
episodes. X-VLA with the target moved 8 cm, where it solves 0 of 20. The reference policy on that
same displaced state, which it solves. The failure is therefore not a property of the state.

Frames are evenly spaced over each episode, extracted from the rollout videos the evaluation writes
and banked in figures/rollout_frames/.

Two drawings from the same frames. figures/vla_rollouts.pdf is the compact one for a 0.42-width wrap
in the main text: the two X-VLA rows only, start, middle and end frames, a short row label on the
left edge and a check or cross on the last frame for how that episode ended; the counts and the
column names go in the caption, not the image. figures/vla_rollouts_full.pdf is the three-row
version with the reference row, kept for the appendix.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SRC = ROOT / "figures" / "rollout_frames"
# Three frames, not four. The figure moved into the Results section, where the body has to lose
# pages, and "early" and "late" told the reader the same thing about the same episode. The columns
# kept are the ones the outcome turns on: where the episode starts, what the arm does in the middle,
# and where it ends up.
COLUMNS = [(0, "start"), (2, "mid-episode"), (3, "end")]
NCOL = len(COLUMNS)

ROWS = [
    ("xvla_standard", "X-VLA\nstandard", "20 of 20", ps.TEXT),
    ("xvla_shift8", "X-VLA\ntarget +8 cm", "0 of 20", ps.ACCENT_DARK),
    ("vlajepa_shift8", "reference\nsame state", "solved", ps.TEXT),
]


def full():
    fig, axes = plt.subplots(len(ROWS), NCOL, figsize=(3.55, 2.45))
    for r, (stem, label, outcome, colour) in enumerate(ROWS):
        for c, (frame, _) in enumerate(COLUMNS):
            ax = axes[r, c]
            img = mpimg.imread(SRC / ("%s_%d.png" % (stem, frame)))
            # Only the empty floor at the very top and bottom is cropped. A tighter crop throws away
            # pixels the source does not have many of, which is what made an earlier version coarse.
            h = img.shape[0]
            ax.imshow(img[int(0.06 * h):int(0.90 * h)], interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(ps.BOX_EDGE)
                s.set_linewidth(0.6)
            if r == 0:
                ax.set_title(COLUMNS[c][1], fontsize=7.0, pad=2.5)
        # Horizontal labels to the left of each row. Rotated ones collided with each other at
        # this row height, and the bottom one was clipped at the canvas edge.
        axes[r, 0].set_ylabel(label, fontsize=6.6, rotation=0, ha="right", va="center", labelpad=7)
        axes[r, 0].text(-0.04, 0.14, outcome, transform=axes[r, 0].transAxes, fontsize=6.4,
                        color=colour, ha="right", va="center")

    # The height is set so the three rows of square frames fill it with no band of white
    # between them, and the margins give the frames as much of the text width as the row
    # labels allow.
    fig.subplots_adjust(left=0.175, right=0.995, top=0.925, bottom=0.005, wspace=0.03, hspace=0.03)
    out = ROOT / "figures" / "vla_rollouts_full.pdf"
    # Default savefig dpi is 100, which rasterised each 360-pixel frame down to 95 pixels and
    # made the figure unreadable on the page. 400 keeps every source pixel: the widest a
    # frame is placed here is about 1.3 in, so 400 dpi carries more than the source has.
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02, dpi=400)
    print("wrote %s at %.2f x %.2f in" % (out.name, *fig.get_size_inches()))


# The compact wrap. Rows are the same task from two initial states; solved says how the episode
# drawn in that row ended, which the last frame shows and the mark only points at.
COMPACT_ROWS = [("xvla_standard", "standard", True), ("xvla_shift8", "+8 cm", False)]
# Tight crop to the part of the frame where anything happens: the arm at the top, the basket at the
# left, the objects and the displaced arm at the right. The lower third is empty floor.
CROP_X, CROP_Y = (0.05, 0.90), (0.0, 0.72)
WIDTH = ps.WRAP_FIG
GUTTER = 0.018          # inches, about 2 px at 110 dpi
LABEL_W = 0.13          # inches, room for one rotated 7 pt label


COMPACT_COLUMNS = [(0, "start"), (3, "end")]
TOP_SIDE = 560          # pixels of the square top-view crop, centred on the target's two positions


def compact():
    """Two rows (standard, +8 cm) of start and end frames, and the +8 cm state from above.

    From the agent camera the +8 cm shift runs mostly along the viewing direction and is barely
    visible (owner, 2026-09-23); from above it is 8 cm on the table. The top view is rendered with
    LIBERO's own environment (scripts/probe_audit/render_topdown.py) for the same initial state,
    mirrored left to right like the policy frames, with the target's standard position dashed and its
    translated position outlined in ACCENT."""
    import json
    from matplotlib.patches import FancyArrowPatch, Rectangle
    ps.apply()
    frames = [[mpimg.imread(SRC / ("%s_%d.png" % (stem, f))) for f, _ in COMPACT_COLUMNS]
              for stem, _, _ in COMPACT_ROWS]
    h, w = frames[0][0].shape[:2]
    y0, y1 = int(CROP_Y[0] * h), int(CROP_Y[1] * h)
    x0, x1 = int(CROP_X[0] * w), int(CROP_X[1] * w)
    nc = len(COMPACT_COLUMNS)
    ratio = (y1 - y0) / (x1 - x0)
    # widths: nc frames, gutters, and a square top view as tall as the two rows
    avail = WIDTH - LABEL_W
    fw = (avail - nc * GUTTER - GUTTER) / (nc + 2 * ratio)
    fh = fw * ratio
    height = 2 * fh + GUTTER
    side = height
    fig = plt.figure(figsize=(WIDTH, height))
    boxes = json.loads((ROOT / "source_snapshots" / "probe_audit" /
                        "task0_topview_bboxes.json").read_text())["renders"]
    for r, (stem, label, solved) in enumerate(COMPACT_ROWS):
        bottom = height - (r + 1) * fh - r * GUTTER
        for c in range(nc):
            left = LABEL_W + c * (fw + GUTTER)
            ax = fig.add_axes([left / WIDTH, bottom / height, fw / WIDTH, fh / height])
            ax.imshow(frames[r][c][y0:y1, x0:x1], interpolation="lanczos", aspect="auto")
            ax.set_axis_off()
            if c == 0:
                # Outline the target on the start frame so it can be matched to the top view:
                # the agentview boxes of the 1024-pixel renders, scaled to these frames and crop.
                b = boxes[("standard", "shift8x")[r]]["agent_mirrored"]["target_bbox_px"]
                k = w / 1024.0
                bx0, by0 = b["x_min"] * k - x0, b["y_min"] * k - y0
                bw, bh = (b["x_max"] - b["x_min"]) * k, (b["y_max"] - b["y_min"]) * k
                ax.add_patch(Rectangle((bx0 - 3, by0 - 3), bw + 6, bh + 6, fc="none",
                                       ec=ps.SUBTEXT if r == 0 else ps.ACCENT,
                                       ls=(0, (2.5, 1.5)) if r == 0 else "-",
                                       lw=0.8 if r == 0 else 1.1))
            if c == nc - 1:
                # The marks of Figure 1: a white check on dark grey, a white cross on ACCENT.
                ax.text(0.05, 0.06, "\u2713" if solved else "\u2717", transform=ax.transAxes,
                        ha="left", va="bottom", fontsize=7, fontweight="bold",
                        family="DejaVu Sans", color="white",
                        bbox=dict(boxstyle="circle,pad=0.12", ec="none",
                                  fc=ps.ROBOT_DARK if solved else ps.ACCENT))
        fig.text(LABEL_W * 0.45 / WIDTH, (bottom + fh / 2) / height, label, rotation=90,
                 ha="center", va="center", fontsize=7)

    boxes = json.loads((ROOT / "source_snapshots" / "probe_audit" /
                        "task0_topview_bboxes.json").read_text())["renders"]
    img = np.ascontiguousarray(mpimg.imread(SRC / "topview_shift8.png")[:, ::-1])
    n = img.shape[1]

    def box(state):
        b = boxes[state]["top"]["target_bbox_px"]
        return n - 1 - b["x_max"], b["y_min"], n - 1 - b["x_min"], b["y_max"]
    (a0, b0, a1, b1), (c0, d0, c1, d1) = box("standard"), box("shift8x")
    cx, cy = (a0 + a1 + c0 + c1) / 4, (b0 + d1) / 2
    # Keep the square crop inside the image: a crop past the edge returns fewer columns, and the
    # extent then stretches them, which drew the outline beside the object it marks.
    X0 = min(max(int(cx - TOP_SIDE / 2), 0), n - TOP_SIDE)
    Y0 = min(max(int(cy - TOP_SIDE / 2), 0), img.shape[0] - TOP_SIDE)
    X1, Y1 = X0 + TOP_SIDE, Y0 + TOP_SIDE
    left = LABEL_W + nc * (fw + GUTTER)
    ax = fig.add_axes([left / WIDTH, 0, side / WIDTH, 1])
    ax.imshow(img[Y0:Y1, X0:X1], interpolation="lanczos", aspect="auto", extent=(X0, X1, Y1, Y0))
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y1, Y0)
    ax.set_axis_off()
    ax.add_patch(Rectangle((a0 - 6, b0 - 6), a1 - a0 + 12, b1 - b0 + 12, fc="none",
                           ec=ps.SUBTEXT, ls=(0, (2.5, 1.5)), lw=0.9))
    ax.add_patch(Rectangle((c0 - 6, d0 - 6), c1 - c0 + 12, d1 - d0 + 12, fc="none",
                           ec=ps.ACCENT, lw=1.3))
    ax.add_patch(FancyArrowPatch(((a0 + a1) / 2, b1 + 8), ((c0 + c1) / 2, d0 - 8),
                                 arrowstyle="-|>", mutation_scale=6, lw=1.0, color=ps.ACCENT))
    ax.text(a0 - 14, (b1 + d0) / 2, "8 cm", ha="right", va="center", fontsize=7,
            color=ps.ACCENT, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.text(0.5, 0.97, "top view", transform=ax.transAxes, ha="center", va="top", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    out = ROOT / "figures" / "vla_rollouts.pdf"
    # Saved at the drawn size so the PDF is the printed width; 400 dpi keeps every source pixel.
    plt.rcParams["savefig.bbox"] = "standard"
    fig.savefig(out, dpi=400, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    print("wrote %s at %.2f x %.2f in" % (out.name, *fig.get_size_inches()))


def main():
    compact()
    plt.close("all")
    plt.rcdefaults()
    matplotlib.use("Agg")
    full()


if __name__ == "__main__":
    main()
