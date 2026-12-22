"""One style for every figure in the paper.

Every fig_*.py imports this module and calls apply() before drawing, so fonts, sizes and the colour
of each policy are the same in every figure. Figures are drawn at their printed size (figsize equals
the width given to \\includegraphics) and never scaled by LaTeX, so the point sizes here are the
sizes on the page: 7 pt ticks and labels against the 10 pt body, never smaller.

Palette. The hues are seaborn's "colorblind" palette, the Okabe-Ito / Wong variant used by Agarwal
et al. (2021), "Deep RL at the Edge of the Statistical Precipice" (NeurIPS 2021 Outstanding Paper):
blue #0173B2, orange #DE8F05, green #029E73, vermilion #D55E00, reddish purple #CC78BC, tan #CA9161,
light pink #FBAFE4, grey #949494, sky blue #56B4E9 (its yellow #ECE133 is not used: it does not read
on white). Colours are defined in this file only; no figure script hard-codes a hex value.

What a colour means, paper-wide (owner, 2026-09-23: "B suddenly turning red is confusing"):
  identity   a colour names one entity and nothing else. Policy A / Policy B in Figure 1
             (POLICY_A blue, POLICY_B green); each real policy (POLICY_COLOR); each LIBERO task
             (TASK_COLOR); each suite (SUITE_COLOR). An entity keeps its colour in every figure, and
             an identity colour is never reused for a condition, a delta or a highlight.
  ACCENT     vermilion, "the change the study reveals". It is applied as emphasis (a thick
             outline, a crown, an arrow, a marker ring, a strike line, or one highlighted element
             such as the collapsed bar), never as the fill that recolours an entity.
  neutral    greys and ink: the baseline, the standard condition, what the benchmark shows.

Rules the owner cited (standard advice for ICLR figures): Okabe-Ito hues for categories; at most six
hues in any one figure (markers and line styles beyond that); viridis / cividis for continuous
scales; a ColorBrewer diverging map for signed effects (PuOr here: positive = purple, so a large
positive effect is never read as the vermilion accent); no pure yellow or lime; every figure must
stay legible in greyscale, which is why an ACCENT outline sits outside a white keyline rather than
directly on a fill of similar lightness.

  policies   five hue families, one per pair of related releases; the two members of a pair differ
             by marker fill (first filled, second open, POLICY_FILLED) and line style (solid,
             dashed, POLICY_LINESTYLE), never by a second hue, and every policy has its own marker.
             A figure about specific policies draws those in POLICY_COLOR and the rest in GREY_RAMP.
  tasks      the ten LIBERO-Object tasks: five hues x (filled, open), a distinct marker per task,
             never vermilion. Consecutive tasks share a hue, so tasks 0, 5 and 8 (the fine-tuning
             study) fall on blue, green and sky blue, the most separable triple of the palette
             (min OKLab distance 0.17 under deuteranopia and protanopia, and distinct in greyscale).
  suites     SUITE_COLOR plus SUITE_MARKER, only in figures that carry no policy colours.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT_WIDTH = 5.5          # inches, ICLR text width
WRAP_FIG = 0.42 * TEXT_WIDTH

# ----- the palette (seaborn "colorblind", Okabe-Ito / Wong) --------------------------------------
CB_BLUE, CB_ORANGE, CB_GREEN, CB_VERMILION = "#0173B2", "#DE8F05", "#029E73", "#D55E00"
CB_PURPLE, CB_TAN, CB_PINK, CB_GREY, CB_SKY = "#CC78BC", "#CA9161", "#FBAFE4", "#949494", "#56B4E9"

# ----- neutral base -----------------------------------------------------------------------------
TEXT = "#222222"
SUBTEXT = "#5f6368"       # secondary text, sub-labels, footers
AXES = "#878787"          # spines, ticks, reference lines
GRID = "#e3e3e3"
BOX_WARM, BOX_COOL, BOX_EDGE = "#f5f2ea", "#eaf0f6", "#c8ccd2"
NA_GREY = "#bdbdbd"       # n/a or unsupported (hatch colour)
# Greys, darkest first. INK is the dark neutral of a before/after or standard/changed pair (the
# "after" or "standard" series); LIGHT the light neutral ("before", "original").
GREY_RAMP = ["#4d4d4d", "#6f6f6f", "#8f8f8f", "#ababab", "#c4c4c4", "#d9d9d9", "#e8e8e8"]
INK = GREY_RAMP[0]
GREY = GREY_RAMP[2]       # a neutral series
LIGHT = GREY_RAMP[4]      # background series, "before", policies not being discussed
RULE = GRID               # row rules on dot plots


def mix(c, f, towards="white"):
    """Colour c moved a fraction f of the way towards `towards` (white by default), as hex."""
    from matplotlib.colors import to_hex, to_rgb
    a, b = to_rgb(c), to_rgb(towards)
    return to_hex([x + (y - x) * f for x, y in zip(a, b)])


# ----- the accent: only for the change the study reveals, only as emphasis ----------------------
ACCENT = CB_VERMILION
ACCENT_TINT = mix(ACCENT, 0.84)          # pale vermilion: a shaded region, the reversed-reading pill
ACCENT_DARK = mix(ACCENT, 0.30, "black")  # vermilion text on a tint
ACCENT_LW = 1.6                          # pt, the emphasis outline
KEYLINE = 0.9                            # pt, the white gap between a fill and its ACCENT outline

# ----- Policy A / Policy B (Figure 1). Green, not orange, for B: orange would clash with a vermilion
# outline.
POLICY_A, POLICY_A_TINT = CB_BLUE, mix(CB_BLUE, 0.85)
POLICY_B, POLICY_B_TINT = CB_GREEN, mix(CB_GREEN, 0.85)

# ----- LIBERO suites (figures without policy colours only) ---------------------------------------
SUITE_COLOR = {"libero_spatial": CB_BLUE, "libero_object": CB_SKY,
               "libero_goal": CB_TAN, "libero_10": CB_PURPLE}
SUITE_MARKER = {"libero_spatial": "s", "libero_object": "o", "libero_goal": "^", "libero_10": "D"}
SUITE_NAME = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal",
              "libero_10": "Long"}
for _k, _n in list(SUITE_NAME.items()):
    SUITE_COLOR[_n] = SUITE_COLOR[_k]
    SUITE_MARKER[_n] = SUITE_MARKER[_k]

# ----- signed effects and continuous scales -----------------------------------------------------
DIVERGING_CMAP = "PuOr"   # ColorBrewer; with a centred norm, positive = purple, negative = orange
CONTINUOUS_CMAP = "cividis"

# ----- policies ---------------------------------------------------------------------------------
FAMILY = {"blue": CB_BLUE, "orange": CB_ORANGE, "green": CB_GREEN, "purple": CB_PURPLE,
          "grey": CB_GREY}
POLICY_COLOR = {           # in the order of Table 1; a pair shares its family hue
    "pi0": FAMILY["blue"],
    "pi0.5": FAMILY["blue"],
    "SmolVLA": FAMILY["orange"],
    "SmolVLA+": FAMILY["orange"],
    "EVO-1": FAMILY["green"],
    "X-VLA": FAMILY["green"],
    "MolmoAct2": FAMILY["grey"],
    "VLA-JEPA": FAMILY["grey"],
    "OpenVLA-OFT": FAMILY["purple"],
    "OpenVLA-OFT+": FAMILY["purple"],
}
# The first member of each pair is filled and solid, the second open and dashed.
POLICY_FILLED = {p: i % 2 == 0 for i, p in enumerate(POLICY_COLOR)}
DASHED = (0, (3.2, 1.6))
POLICY_LINESTYLE = {p: "-" if POLICY_FILLED[p] else DASHED for p in POLICY_COLOR}
POLICY_MARKER = {
    "pi0": "o", "pi0.5": "s", "SmolVLA": "^", "SmolVLA+": "v", "EVO-1": "D",
    "X-VLA": "P", "MolmoAct2": "X", "VLA-JEPA": "h", "OpenVLA-OFT": "<", "OpenVLA-OFT+": ">",
}
POLICY_LABEL = {
    "pi0": r"$\pi_0$", "pi0.5": r"$\pi_{0.5}$", "SmolVLA": "SmolVLA", "SmolVLA+": "SmolVLA-LP",
    "EVO-1": "EVO-1", "X-VLA": "X-VLA", "MolmoAct2": "MolmoAct2", "VLA-JEPA": "VLA-JEPA",
    "OpenVLA-OFT": "OpenVLA-OFT", "OpenVLA-OFT+": "OpenVLA-OFT-LP",
}
POLICY_ORDER = list(POLICY_COLOR)

# ----- LIBERO-Object tasks (benchmark.get_task() order) -----------------------------------------
_TASK_HUES = (CB_BLUE, CB_ORANGE, CB_GREEN, CB_PURPLE, CB_SKY)
TASK_COLOR = [_TASK_HUES[k // 2] for k in range(10)]
TASK_FILLED = [k % 2 == 0 for k in range(10)]
TASK_MARKER = ["o", "s", "D", "^", "v", "*", "p", "h", "X", ">"]
TASK_MS = {"o": 3.6, "s": 3.3, "D": 3.0, "^": 3.8, "v": 3.8, "*": 5.0, "p": 4.0, "h": 4.0,
           "X": 4.0, ">": 3.8}


def sequential_blue_cmap():
    """One-sided magnitude scale in the paper's blue: near white, then POLICY_A (the blue of Figure 1
    and the takeaway boxes, #0173B2), then a darker shade of the same hue. Owner 2026-09-24: the
    heatmap's purple did not match the rest of the paper; one blue throughout reads as one design."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "paper_blue", [mix(CB_BLUE, 0.96), CB_BLUE, mix(CB_BLUE, 0.45, "black")])


def diverging_cmap(name=None):
    return plt.get_cmap(DIVERGING_CMAP)


# Schematic figures (Figure 1). The "benchmark" row is the cool neutral box, the "study" row a very
# pale vermilion; pills are neutral grey, or pale vermilion for the reading the study reverses.
TINT_BASE, EDGE_BASE, PILL_BASE = BOX_COOL, BOX_EDGE, mix(SUBTEXT, 0.80)
TINT_ACCENT, EDGE_ACCENT, PILL_ACCENT = mix(ACCENT, 0.94), mix(ACCENT, 0.60), ACCENT_TINT
DIVIDER = BOX_EDGE                                 # thin rules between schematic columns
ROBOT_LIGHT, ROBOT_EDGE = "#d9d9d9", AXES          # robot arm links and outlines
ROBOT_DARK = "#4d4d4d"                             # joints, gripper, base collar
OBJECT_FILL, OBJECT_RIM = GREY_RAMP[1], GREY_RAMP[4]   # the manipulated object: a neutral
TABLE_TOP, TABLE_LEG = "#ababab", "#c4c4c4"

LINE, MARKER, REF_LINE = 1.2, 4.0, 0.7
OPEN_SHRINK = 0.5         # pt taken off an open marker so it matches a filled one visually


def apply():
    plt.rcParams.update({
        # Serif to match the Times body text (owner, 2026-09-23: the sans, 7 pt, minimal versions
        # read as thin next to the GPT drafts). Base 8 pt, titles 9 pt.
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": AXES,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": AXES,
        "ytick.color": AXES,
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.linewidth": LINE,
        "lines.markersize": MARKER,
        "lines.markeredgewidth": 0.5,
        "axes.titlepad": 3,
        "image.cmap": CONTINUOUS_CMAP,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def color(policy):
    return POLICY_COLOR[policy]


def marker(policy):
    return POLICY_MARKER[policy]


def label(policy):
    return POLICY_LABEL[policy]


def linestyle(policy):
    return POLICY_LINESTYLE[policy]


def marker_kw(policy, ms=MARKER, mew_open=1.0, mew_filled=0.5):
    """Line2D marker keywords for a policy: its marker, filled in its colour with a white edge for
    the first member of a pair, open (white face, coloured edge) for the second."""
    c = POLICY_COLOR[policy]
    if POLICY_FILLED[policy]:
        return dict(marker=POLICY_MARKER[policy], ms=ms, mfc=c, mec="white", mew=mew_filled)
    # an open marker reads larger than a filled one of the same size: draw it slightly smaller
    return dict(marker=POLICY_MARKER[policy], ms=ms - OPEN_SHRINK, mfc="white", mec=c,
                mew=mew_open)


def task_kw(task, ms=None, mew_open=0.9, mew_filled=0.3):
    """Line2D marker keywords for a LIBERO-Object task: its marker and hue, filled or open."""
    mk = TASK_MARKER[task]
    c = TASK_COLOR[task]
    size = TASK_MS[mk] if ms is None else ms
    if TASK_FILLED[task]:
        return dict(marker=mk, ms=size, mfc=c, mec="white", mew=mew_filled)
    return dict(marker=mk, ms=size - OPEN_SHRINK, mfc="white", mec=c, mew=mew_open)
