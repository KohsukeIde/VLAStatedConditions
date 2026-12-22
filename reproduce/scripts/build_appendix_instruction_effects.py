#!/usr/bin/env python3
"""Merged instruction-repair effect table for the restructured appendix (Worker 1, 2026-09-24
appendix restructure). Replaces three separate tables with one: the former tab:instruction-intervals
(delta and its 95% instance-bootstrap interval, all ten configurations), tab:instruction-full (N,
original and repaired success for the eight configurations other than OpenVLA-OFT) and
tab:oft-coverage (the two OpenVLA-OFT columns' paired instance count).

Every row is computed the same way scripts/build_instruction_intervals.py computes its own rows:
source_snapshots/eval_table_libero_plus_<suite>.csv and source_snapshots/labels_<suite>.csv, read
through the shared scripts/instance_bootstrap.py loader, same policy list, same paired instance
bootstrap (B = 10,000, seed 20260925). N is the number of instances with a recorded outcome under
both instructions: the full suite for the eight base configurations, and a smaller paired count for
the two OpenVLA-OFT columns, whose runs are missing a record for some instances (Appendix
app:instruction-tables discusses the two OpenVLA-OFT columns' coverage; their full-suite worst-case
bound over the missing outcomes is stated there, not recomputed here, because it also needs the
attempted-run counts that source_snapshots/eval_table_libero_plus_<suite>.csv does not carry).

Layout (appendix compression, 2026-09-24 second pass): rows are the ten configurations (two lines
each: rates and point change, then the interval in scriptsize under its suite group), column
groups are the four suites with Original / Repaired / Delta [95% CI] each, and one footer row gives N
per suite for the eight base configurations and the two OpenVLA-OFT rows (dagger). The former
layout was one row per configuration x suite with N in its own column.

Writes tables/appendix_instruction_effects.tex.
"""
import sys
from pathlib import Path

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
sys.path.insert(0, str(ROOT / "scripts"))
from instance_bootstrap import load_suite, instance_draws, interval, signed, ci_text  # noqa: E402

SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
SHOW = {"libero_object": "Object", "libero_spatial": "Spatial", "libero_goal": "Goal",
        "libero_10": "Long"}
POLICIES = ["pi0", "pi05", "smolvla", "smolvla_plus", "vlajepa", "molmoact2", "evo1", "xvla",
            "oft", "oftplus_sii"]
SHOWN = {"pi0": r"$\pi_0$", "pi05": r"$\pi_{0.5}$", "smolvla": "SmolVLA", "smolvla_plus": "SmolVLA-LP",
         "vlajepa": "VLA-JEPA", "molmoact2": "MolmoAct2", "evo1": "EVO-1", "xvla": "X-VLA",
         "oft": "OpenVLA-OFT", "oftplus_sii": "OpenVLA-OFT-LP"}
OFT = {"oft", "oftplus_sii"}
B = 10000
SEED_INSTANCE = 20260925  # same draw as scripts/build_instruction_intervals.py's instance bootstrap


def analyse(suite):
    import numpy as np
    cols = [c for p in POLICIES for c in (p, p + "_cleanlang")]
    tasks, X = load_suite(suite, cols)
    orig, rep = X[:, 0::2], X[:, 1::2]
    mask = ((orig >= 0) & (rep >= 0)).astype(float)
    n = mask.sum(axis=0)
    diff = np.where(mask > 0, rep - orig, 0).astype(float)
    delta = 100 * (diff * mask).sum(axis=0) / n
    orig_pct = 100 * (orig.astype(float) * mask).sum(axis=0) / n
    rep_pct = 100 * (rep.astype(float) * mask).sum(axis=0) / n
    inst = 100 * instance_draws(diff, mask, B, SEED_INSTANCE)
    out = {}
    for k, p in enumerate(POLICIES):
        assert abs((rep_pct[k] - orig_pct[k]) - delta[k]) < 1e-6, (suite, p, "delta mismatch")
        out[p] = {"n": int(n[k]), "orig": float(orig_pct[k]), "rep": float(rep_pct[k]),
                   "delta": float(delta[k]), "ci": interval(inst[:, k])}
    return out


def main():
    res = {s: analyse(s) for s in SUITES}
    # Compact grid (appendix compression, 2026-09-24 second pass): one row per configuration and
    # one three-column group per suite (Original, Repaired, Delta [95% CI]) instead of one row per
    # configuration x suite. N is constant across the eight base configurations within a suite, so
    # it moves to a single footer row that also carries the two OpenVLA-OFT paired counts.
    # Each configuration takes two lines: the rates and the point change, then the interval in
    # \scriptsize right-aligned under its suite group, which keeps the twelve numeric columns
    # inside the text width at \footnotesize instead of scaling the whole table down.
    lines = []
    for p in POLICIES:
        name = SHOWN[p] + (r"$^\dagger$" if p in OFT else "")
        top, low = [], []
        for s in SUITES:
            r = res[s][p]
            top += ["%.1f" % r["orig"], "%.1f" % r["rep"], signed(r["delta"])]
            low.append(r"\multicolumn{3}{r}{\scriptsize %s}" % ci_text(r["ci"]))
        lines.append(" & ".join([name] + top) + r" \\[-1.5pt]")
        lines.append(" & ".join([""] + low) + r" \\")
    n_cells = []
    for s in SUITES:
        base_n = {res[s][p]["n"] for p in POLICIES if p not in OFT}
        assert len(base_n) == 1, (s, "the eight base configurations do not share one N")
        n_cells.append(r"\multicolumn{3}{c}{%d / %d / %d}"
                       % (base_n.pop(), res[s]["oft"]["n"], res[s]["oftplus_sii"]["n"]))
    lines += [r"\midrule",
              " & ".join([r"$N$: eight / OFT$^\dagger$ / OFT-LP$^\dagger$"] + n_cells) + r" \\"]

    group_header = " & " + " & ".join(r"\multicolumn{3}{c}{%s}" % SHOW[s] for s in SUITES) + r" \\"
    rules = "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * k, 4 + 3 * k) for k in range(len(SUITES)))
    col_header = "Policy & " + " & ".join([r"Orig. & Rep. & $\Delta$ [95\% CI]"] * len(SUITES)) + r" \\"
    table = "\n".join([r"\begin{tabular}{l" + "rrr" * len(SUITES) + "}", r"\toprule",
                       group_header, rules, col_header, r"\midrule"]
                      + lines + [r"\bottomrule", r"\end{tabular}"])
    (ROOT / "tables" / "appendix_instruction_effects.tex").write_text(
        "% Generated by scripts/build_appendix_instruction_effects.py from "
        "source_snapshots/eval_table_libero_plus_<suite>.csv and source_snapshots/labels_<suite>.csv "
        "(B = 10,000, seed 20260925), merging the former tab:instruction-intervals, "
        "tab:instruction-full and tab:oft-coverage; rows are configurations, column groups are "
        "suites, and the footer row is N (eight base configurations / OpenVLA-OFT / OpenVLA-OFT+).\n"
        + table + "\n")
    print("wrote tables/appendix_instruction_effects.tex (%d configuration rows, %d suite groups)"
          % (len(POLICIES), len(SUITES)))


if __name__ == "__main__":
    main()
