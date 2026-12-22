#!/usr/bin/env python3
"""What a change of protocol does to the difference between two policies.

Section 3.4 claims that a protocol change can alter which of two policies is ahead, and that the
instruction repair and the executed horizon differ in who that happens to. Each point is one pair of
policies on one suite: its margin (the difference between the two success rates, in points) before
the change on the horizontal axis and after it on the vertical axis. A point on the dashed diagonal
is a pair the change leaves alone; a point in a shaded quadrant is a pair whose order the change
reverses. Colour and marker are the suite (plot_style.SUITE_COLOR / SUITE_MARKER).

(a) Instruction repair: the 45 pairs of the ten policies on each of the four LIBERO-Plus suites,
    under the shipped instruction against the repaired one. A supported reversal (both orders
    resolved by the paired instance-level interval of the record, with opposite sign) takes an
    ACCENT ring, drawn outside a white keyline so it stays visible in greyscale.
(b) Execution horizon: the 15 pairs of the six policies of the horizon study on each of the four
    LIBERO suites, each policy at its own configured default (fifty, thirty for X-VLA) against both
    at ten. The horizon records hold a rate and a count, so a difference is resolved by an unpaired
    interval that treats the two runs as independent, the wider and so the conservative choice; a
    reversal with both differences resolved takes the same ACCENT ring.

The macros this script writes are unchanged by the drawing: they count reversals on LIBERO-Object
only, the instruction arm over its 45 pairs and the horizon arm between h=50 and h=10 over the five
policies released at fifty, plus the h=25 contrasts every policy shares. X-VLA ships thirty and has
no run at fifty, which is why the text's horizon arm has five policies and panel (b), which uses each
policy's own default, has six.

Input: data/ordering_map.json and data/horizon_curve.json. Writes figures/reversal.pdf,
figures/reversal.plotted.json and tables/reversal_numbers.tex.
"""
import itertools
import json
import math
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402
from fig_horizon_curve import DEFAULT_H, SN, SUITES  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SUITE = "libero_object"
WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def words(n):
    return WORDS[n] if n < len(WORDS) else str(n)


SMOL = {"smolvla", "smolvla_plus"}
W, H = ps.TEXT_WIDTH, 2.8
SUITE_COLOR = ps.SUITE_COLOR
SUITE_MARKER = ps.SUITE_MARKER
FLIP_FILL = ps.mix(ps.ACCENT_TINT, 0.35)   # the two quadrants where the order changes
FLIP_TEXT = ps.ACCENT_DARK
FLIP_EDGE = ps.ACCENT                      # the ring around a supported reversal (emphasis)
# A supported reversal: the suite marker, inside a white disc (the keyline), inside an ACCENT ring.
RING = dict(marker="o", ms=7.6, mfc="white", mec=FLIP_EDGE, mew=ps.ACCENT_LW)
MS_POINT, MS_FLIP = 3.2, 4.0


def resolved(p_a, n_a, p_b, n_b):
    """Is the difference between two rates separated from zero at 95 per cent?

    The instruction side carries a paired instance-level interval. The horizon records hold a rate
    and a count, so its interval here treats the two runs as independent. Two runs of the same
    instances are positively correlated, so an unpaired interval is the wider one, and a pair that
    clears it would also clear the paired version.
    """
    d = p_a - p_b
    return d, abs(d) > 1.96 * math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)


def instruction_pairs():
    rows = json.loads((ROOT / "data" / "ordering_map.json").read_text())["pairs"][SUITE]
    out = []
    for key, v in rows.items():
        a, b = key.split("|")
        out.append((a, b, v["shipped"]["point"], v["repaired"]["point"],
                    v["shipped"]["state"] != "unresolved", v["repaired"]["state"] != "unresolved"))
    return out


def horizon_at(hi, lo):
    """Supported reversals between two fixed horizons, and how many avoid the SmolVLA pair."""
    rows = json.loads((ROOT / "data" / "horizon_curve.json").read_text())
    at = {}
    for r in rows:
        if r["suite"] == SUITE:
            at.setdefault(r["horizon"], {})[r["policy"]] = (r["success_pct"] / 100.0, r["n"])
    shared = sorted(set(at[hi]) & set(at[lo]))
    n = c = f = 0
    for a, b in itertools.combinations(shared, 2):
        n += 1
        d1, ok1 = resolved(*at[hi][a], *at[hi][b])
        d2, ok2 = resolved(*at[lo][a], *at[lo][b])
        if d1 * d2 < 0 and ok1 and ok2:
            c += 1
            f += 0 if {a, b} & SMOL else 1
    return len(shared), n, c, f


def horizon_pairs():
    rows = json.loads((ROOT / "data" / "horizon_curve.json").read_text())
    at = {}
    for r in rows:
        if r["suite"] == SUITE:
            at.setdefault(r["horizon"], {})[r["policy"]] = (r["success_pct"] / 100.0, r["n"])
    shared = sorted(set(at[50]) & set(at[10]))
    out = []
    for a, b in itertools.combinations(shared, 2):
        d50, ok50 = resolved(*at[50][a], *at[50][b])
        d10, ok10 = resolved(*at[10][a], *at[10][b])
        out.append((a, b, 100 * d50, 100 * d10, ok50, ok10))
    return out


def count_flips(pairs):
    """Supported reversals and how many are free of a SmolVLA variant: the order is opposite in the
    two conditions and both differences are resolved."""
    crossed = free = 0
    for a, b, before, after, ok_before, ok_after in pairs:
        if before * after < 0 and ok_before and ok_after:
            crossed += 1
            free += 0 if {a, b} & SMOL else 1
    return crossed, free


def instruction_all():
    """Every pair on every LIBERO-Plus suite, in points, with whether each order is resolved."""
    rows = json.loads((ROOT / "data" / "ordering_map.json").read_text())["pairs"]
    out = {}
    for suite in SUITES:
        out[suite] = []
        for key, v in rows[suite].items():
            a, b = key.split("|")
            out[suite].append((a, b, v["shipped"]["point"], v["repaired"]["point"],
                               v["shipped"]["state"] != "unresolved",
                               v["repaired"]["state"] != "unresolved"))
    return out


PAIRED = {(r["suite"], r["a"], r["b"]): r for r in json.loads(
    (ROOT / "data" / "horizon_reversals_paired.json").read_text())} \
    if (ROOT / "data" / "horizon_reversals_paired.json").exists() else {}


def horizon_all():
    """Every pair of the horizon-study policies on every suite: each at its own configured default
    against both at h = 10, in points, with the same unpaired resolution as horizon_at()."""
    rows = json.loads((ROOT / "data" / "horizon_curve.json").read_text())
    cell = {(r["policy"], r["suite"], r["horizon"]): (r["success_pct"] / 100.0, r["n"])
            for r in rows}
    out = {}
    for suite in SUITES:
        pols = sorted(p for p in DEFAULT_H if (p, suite, DEFAULT_H[p]) in cell
                      and (p, suite, 10) in cell)
        out[suite] = []
        for a, b in itertools.combinations(pols, 2):
            # Resolution from the paired bootstrap over initial states (build_horizon_endpoint_counts.py),
            # the rule Appendix A.2 states and Section 4.4 counts with; the points stay the rates.
            dd = cell[a, suite, DEFAULT_H[a]][0] - cell[b, suite, DEFAULT_H[b]][0]
            d10 = cell[a, suite, 10][0] - cell[b, suite, 10][0]
            pr = PAIRED.get((suite, a, b)) or PAIRED.get((suite, b, a))
            okd, ok10 = (pr["resolved_default"], pr["resolved_h10"]) if pr else (False, False)
            out[suite].append((a, b, 100 * dd, 100 * d10, okd, ok10))
    return out


def ax_in(fig, left, bottom, width, height):
    return fig.add_axes([left / W, bottom / H, width / W, height / H])


def scatter(ax, by_suite, lim, step):
    """One panel: shaded order-change quadrants, the diagonal, and every pair as a point."""
    ax.add_patch(plt.Rectangle((-lim, 0), lim, lim, fc=FLIP_FILL, ec="none", zorder=0))
    ax.add_patch(plt.Rectangle((0, -lim), lim, lim, fc=FLIP_FILL, ec="none", zorder=0))
    ax.axhline(0, color=ps.TEXT, lw=0.6, zorder=1)
    ax.axvline(0, color=ps.TEXT, lw=0.6, zorder=1)
    ax.plot([-lim, lim], [-lim, lim], color=ps.AXES, lw=0.7, ls=(0, (3, 2)), zorder=1)
    drawn, flips = {}, {}
    for suite in SUITES:
        pairs = by_suite[suite]
        c = SUITE_COLOR[suite]
        drawn[suite] = []
        flips[suite] = []
        for a, b, x, y, okx, oky in pairs:
            flip = x * y < 0 and okx and oky
            drawn[suite].append({"pair": "%s|%s" % (a, b), "before": round(x, 4),
                                 "after": round(y, 4), "supported_reversal": flip})
            if flip:
                flips[suite].append("%s|%s" % (a, b))
            mk = SUITE_MARKER[suite]
            if flip:
                ax.plot(x, y, ls="", zorder=4, clip_on=False, **RING)
            ax.plot(x, y, mk, ms=MS_FLIP if flip else MS_POINT, mfc=c,
                    alpha=1.0 if flip else 0.8, mec="white", mew=0.35,
                    zorder=4.5 if flip else 3, clip_on=False)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ticks = list(range(-int(lim // step) * step, int(lim // step) * step + 1, step))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal")
    ax.tick_params(axis="both", pad=1.5)
    for tx, ty, ha, va in ((-0.96, 0.96, "left", "top"), (0.96, -0.96, "right", "bottom")):
        ax.text(tx * lim, ty * lim, "order changes", ha=ha, va=va, fontsize=7.5,
                color=FLIP_TEXT, style="italic", zorder=5)
    return drawn, flips


def main():
    ps.apply()
    fig = plt.figure(figsize=(W, H))
    side = 1.80
    axa = ax_in(fig, 0.55, 0.64, side, side)
    axb = ax_in(fig, 3.35, 0.64, side, side)
    ins_all, hor_all = instruction_all(), horizon_all()
    lim_a = 5 * math.ceil(max(max(abs(p[2]), abs(p[3])) for v in ins_all.values() for p in v) / 5 + 1)
    lim_b = 5 * math.ceil(max(max(abs(p[2]), abs(p[3])) for v in hor_all.values() for p in v) / 5 + 1)
    drawn_a, flips_a = scatter(axa, ins_all, lim_a, 40)
    drawn_b, flips_b = scatter(axb, hor_all, lim_b, 20)
    axa.set_xlabel("margin under the original instruction", labelpad=2)
    axa.set_ylabel("margin under the repaired instruction", labelpad=1)
    axb.set_xlabel("margin with each at its default", labelpad=2)
    axb.set_ylabel("margin with both at $h$ = 10", labelpad=1)
    npa = sum(len(v) for v in ins_all.values())
    npb = sum(len(v) for v in hor_all.values())
    for ax, x_in, head, sub in (
            (axa, 0.55, "(a) Instruction repair",
             "LIBERO-Plus, %d pairs $\\times$ %d suites, margin in points" % (len(ins_all[SUITE]), len(SUITES))),
            (axb, 3.35, "(b) Execution horizon",
             "LIBERO, %d pairs $\\times$ %d suites, margin in points" % (len(hor_all[SUITE]), len(SUITES)))):
        cx = (x_in + side / 2) / W
        fig.text(cx, (H - 0.02) / H, head, ha="center", va="top", fontsize=9, fontweight="bold")
        fig.text(cx, (H - 0.18) / H, sub, ha="center", va="top", fontsize=8)

    handles = [plt.Line2D([], [], ls="", label="Suite")]
    handles += [plt.Line2D([], [], ls="", marker=SUITE_MARKER[s], ms=4.0, mfc=SUITE_COLOR[s],
                           mec="white", mew=0.35, label=SN[s]) for s in SUITES]
    ring = (plt.Line2D([], [], ls="", **RING),
            plt.Line2D([], [], ls="", marker="o", ms=MS_FLIP, mfc=ps.GREY, mec="white", mew=0.35))
    handles += [ring, plt.Line2D([], [], color=ps.AXES, lw=0.7, ls=(0, (3, 2)), label="$y = x$")]
    labels = [h.get_label() if not isinstance(h, tuple) else "reversal" for h in handles]
    leg = fig.legend(handles=handles, labels=labels, loc="center", ncol=len(handles),
                     handler_map={tuple: HandlerTuple(ndivide=1)},
                     bbox_to_anchor=(0.5, 0.14 / H), handlelength=1.2, handletextpad=0.35,
                     columnspacing=1.0, borderaxespad=0.0, frameon=False, fontsize=7.5)
    leg.get_texts()[0].set_fontweight("bold")
    (getattr(leg, "legend_handles", None) or leg.legendHandles)[0].set_visible(False)
    fig.add_artist(FancyBboxPatch((0.55 / W, 0.02 / H), (W - 1.1) / W, 0.24 / H,
                                  boxstyle="round,pad=0,rounding_size=0.012",
                                  transform=fig.transFigure, fc=ps.BOX_WARM, ec=ps.BOX_EDGE, lw=0.6,
                                  zorder=-1))
    out = ROOT / "figures" / "reversal.pdf"
    # Saved at the drawn size: the figure is placed at full text width and never scaled.
    plt.rcParams["savefig.bbox"] = "standard"
    fig.savefig(out)
    (ROOT / "figures" / "reversal.plotted.json").write_text(json.dumps(
        {"a_instruction_points": drawn_a, "b_horizon_points": drawn_b,
         "a_supported_reversals": flips_a, "b_supported_reversals": flips_b,
         "b_default_h": DEFAULT_H}, indent=1, sort_keys=True) + "\n")
    print("panel (a): %d points, supported reversals per suite %s"
          % (npa, {k: len(v) for k, v in flips_a.items()}))
    print("panel (b): %d points, supported reversals per suite %s"
          % (npb, {k: len(v) for k, v in flips_b.items()}))
    for suite, v in flips_b.items():
        for key in v:
            print("  (b) %s: %s" % (suite, key))

    # The macros, computed exactly as before the redraw: LIBERO-Object only.
    ins = instruction_pairs()
    hor = horizon_pairs()
    c1, f1 = count_flips(ins)
    c2, f2 = count_flips(hor)

    lines = [r"\newcommand{\RevInstrPairs}{%d}" % len(ins),
             r"\newcommand{\RevInstrCross}{%d}" % c1,
             r"\newcommand{\RevInstrFree}{%d}" % f1,
             r"\newcommand{\RevHorPairs}{%d}" % len(hor),
             r"\newcommand{\RevHorCross}{%d}" % c2,
             r"\newcommand{\RevHorFree}{%d}" % f2,
             r"\newcommand{\RevHorPolicies}{%s}" % words(len(set(sum([[a, b] for a, b, *_ in hor], []))))]
    # The same contrast at the two horizons every policy in the study shares, so a reader can see
    # that how often an order reverses depends on how far the horizon moves.
    for tag, hi, lo in (("Near", 25, 10), ("Short", 25, 5)):
        pol, npair, cross, free = horizon_at(hi, lo)
        # Counts here are printed as digits against their denominator, because the sentence has to
        # read for a zero as well, and "no of the fifteen" does not.
        lines += [r"\newcommand{\RevHor%sPolicies}{%s}" % (tag, words(pol)),
                  r"\newcommand{\RevHor%sPairs}{%d}" % (tag, npair),
                  r"\newcommand{\RevHor%sCross}{%d}" % (tag, cross),
                  r"\newcommand{\RevHor%sFree}{%d}" % (tag, free)]
        print("h=%d against h=%d: %d policies, %d pairs, %d reverse, %d of those free of SmolVLA"
              % (hi, lo, pol, npair, cross, free))
    (ROOT / "tables" / "reversal_numbers.tex").write_text(
        "% Generated by scripts/fig_reversal.py.\n" + "\n".join(lines) + "\n")
    print("instruction: %d pairs, %d reverse, %d of those free of SmolVLA" % (len(ins), c1, f1))
    print("horizon:     %d pairs, %d reverse, %d of those free of SmolVLA" % (len(hor), c2, f2))
    print("wrote %s at %.2f x %.2f in" % (out.name, *fig.get_size_inches()))


if __name__ == "__main__":
    main()
