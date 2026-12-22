#!/usr/bin/env python3
"""Display names for the eight models, imported by build_goal_instruction.py.

This module also has LaTeX table-writing code (rebuilding the neutral-suffix table from
data/suffix_curve.json) that is not part of the experiment or analysis and is not included here.
Only the SHOW mapping that build_goal_instruction.py imports is kept.
"""

SHOW = {"pi0": r"$\pi_0$", "pi05": r"$\pi_{0.5}$", "smolvla": "SmolVLA", "smolvla_plus": "SmolVLA+",
        "evo1": "EVO-1", "xvla": "X-VLA", "vlajepa": "VLA-JEPA", "molmoact2": "MolmoAct2"}
