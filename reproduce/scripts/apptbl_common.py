#!/usr/bin/env python3
"""Shared formatting helpers for appendix tables.

Fractions use decimal half-up rounding to three places before conversion to percentages
with one decimal. Signed changes use LaTeX math signs ("$+$4.0", "$-$5.4").
This module writes no tables; builders import its formatting and display names.
"""

# Display names exactly as the main text writes them (v2 spec, Common style).
NAME = {
    "pi0": r"$\pi_0$", "pi0.5": r"$\pi_{0.5}$", "pi05": r"$\pi_{0.5}$",
    "SmolVLA": "SmolVLA", "smolvla": "SmolVLA",
    "SmolVLA+": "SmolVLA-LP", "smolvla_plus": "SmolVLA-LP",
    "X-VLA": "X-VLA", "xvla": "X-VLA",
    "VLA-JEPA": "VLA-JEPA", "vlajepa": "VLA-JEPA",
    "EVO-1": "EVO-1", "evo1": "EVO-1",
    "MolmoAct2": "MolmoAct2", "molmoact2": "MolmoAct2",
    "OpenVLA-OFT": "OpenVLA-OFT", "oft": "OpenVLA-OFT",
    "OpenVLA-OFT+": "OpenVLA-OFT-LP", "oftplus": "OpenVLA-OFT-LP",
}

# The five ranked models (v2 spec item 2's own order: pi0, pi0.5, SmolVLA, SmolVLA+, X-VLA).
RANKED5 = ["pi0", "pi0.5", "SmolVLA", "SmolVLA+", "X-VLA"]

SUITE_SHOW = {"libero_object": "Object", "libero_spatial": "Spatial",
              "libero_goal": "Goal", "libero_10": "Long"}


def exact3(x):
    """x rounded to three places on its decimal value, ties away from zero. Formatting the binary
    float with "%.3f" instead rounds 0.7675 (99.0 - 22.25 points) down to 0.767 and -0.0875 to -0.087,
    since neither is exact in binary; round(x, 9) first removes the noise of the arithmetic."""
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(round(float(x), 9))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def three(x):
    """Round a fraction to three places first, the paper's convention before the percent step."""
    return exact3(x)


def pct(x):
    """Plain success percentage, one decimal, no sign, no % sign."""
    return "%.1f" % (100.0 * three(x))


def spct(x):
    """Signed change in percentage points, true minus, both signs wrapped in math
    ("$+$4.0", "$-$5.4"), per the v2 spec's Common style."""
    v = 100.0 * three(x)
    sign = r"$+$" if v >= 0 else r"$-$"
    return "%s%.1f" % (sign, abs(v))


def interval(lo, hi):
    """A signed 95%/90% interval beside its value, footnotesize, per the v2 spec's Common style."""
    return r"{\footnotesize [%s, %s]}" % (spct(lo), spct(hi))


def valci(x, lo, hi):
    return "%s %s" % (spct(x), interval(lo, hi))
