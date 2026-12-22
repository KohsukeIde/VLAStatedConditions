#!/usr/bin/env python3
"""Preregistered paired confirmation (per-instance seeds, 2026-09-15): parse the cluster analysis
report (source_snapshots/pairedrng_analysis.md, written by scratch/pairedrng_analyze.py on the
executed outputs) into appendix tables and prose macros.

Outputs
  tables/pairedrng_confirmation.tex  configuration x horizon rows, suite columns: pooled paired
                                     instruction effect with the replicate-level 95% t-interval (n=3)
  tables/pairedrng_interaction.tex   configuration rows, suite columns: interaction I with interval
  tables/pairedrng_numbers.tex       macros used by the prose
  data/pairedrng_analysis.json       the parsed numbers

The confirmation criterion is the preregistered one: for every (configuration, suite) whose matrix
effect at h=50 exceeds 5 points, the pooled paired difference at h=50 must have the matrix sign and
an interval excluding zero; cells within 5 points are consistent whatever the interval does.
Nothing here is pooled with the broad matrix."""
import json
import re
from pathlib import Path

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SRC = ROOT / "source_snapshots" / "pairedrng_analysis.md"
SUITES = [("libero_object", "Object"), ("libero_spatial", "Spatial"), ("libero_goal", "Goal"), ("libero_10", "Long")]
POLICIES = [("pi0", r"$\pi_0$"), ("pi05", r"$\pi_{0.5}$"), ("smolvla", "SmolVLA"), ("smolvla_plus", "SmolVLA-LP")]
NAME = dict(POLICIES)


def sections(text):
    out, key = {}, None
    for line in text.splitlines():
        m = re.match(r"## (\d+)\.", line)
        if m:
            key = int(m.group(1)); out[key] = []
        elif key is not None and line.startswith("|") and not re.match(r"\|\s*-", line) and not line.startswith("| policy"):
            out[key].append([c.strip() for c in line.strip().strip("|").split("|")])
    return out


def num(s):
    return float(s.replace("+", ""))


def interval(s):
    lo, hi = s.strip("[]").split(",")
    return num(lo), num(hi)


def sgn(v, nd=1):
    s = ("%+." + str(nd) + "f") % v
    return s.replace("-", "$-$") if s.startswith("-") else s


def bare(v):
    return ("%.1f" % v).replace("-", "$-$")


def cell(mean, lo, hi):
    return "%s [%s, %s]" % (sgn(mean), bare(lo), bare(hi))


text = SRC.read_text()
sec = sections(text)
pooled = {}   # (policy, horizon, suite) -> (mean, se, lo, hi)
for policy, horizon, suite, mean, se, ci, n in sec[2]:
    lo, hi = interval(ci); pooled[(policy, int(horizon), suite)] = (num(mean), float(se), lo, hi)
over_suites = {}
for policy, horizon, mean, se, ci in sec[3]:
    lo, hi = interval(ci); over_suites[(policy, int(horizon))] = (num(mean), float(se), lo, hi)
inter = {}
for policy, suite, reps, mean, se, ci in sec[4]:
    lo, hi = interval(ci); inter[(policy, suite)] = (num(mean), float(se), lo, hi, [num(x) for x in reps.split(",")])
agree = {}
for policy, horizon, suite, cond, pct in sec[5]:
    agree[(policy, int(horizon), suite, cond)] = float(pct)
percell = {}
for policy, horizon, suite, rep, n, sh, rp, delta, gained, lost, p in sec[1]:
    percell[(policy, int(horizon), suite, int(rep))] = dict(n=int(n), shipped=float(sh), repaired=float(rp), delta=num(delta), gained=int(gained), lost=int(lost), p=float(p))

# preregistered criterion against the broad matrix (full population, fix53 tables)
matrix = {(r["suite"], r["policy"]): r["delta_pp"] for r in json.loads((ROOT / "data" / "instruction_effects.json").read_text())}
criterion = []
for p, _ in POLICIES:
    for s, _ in SUITES:
        m = matrix[(s, p)]; mean, se, lo, hi = pooled[(p, 50, s)]
        large = abs(m) > 5
        ok = (mean * m > 0 and (lo > 0 or hi < 0)) if large else True
        criterion.append(dict(policy=p, suite=s, matrix=round(m, 1), confirmation=mean, lo=lo, hi=hi, tested=large, met=ok))
tested = [c for c in criterion if c["tested"]]
met = [c for c in tested if c["met"]]
# The renderer must be able to print a failed confirmation. Integrity of the inputs is asserted;
# the outcome of the registered hypothesis is exported as data .
for c in criterion:
    assert c["lo"] <= c["confirmation"] <= c["hi"], ("interval does not contain its point estimate", c)
i_excl = [(p, s) for (p, s), v in inter.items() if v[2] > 0 or v[3] < 0]
i_half = [(v[3] - v[2]) / 2 for v in inter.values()]
i_maxabs = max(inter.items(), key=lambda kv: abs(kv[1][0]))
# every descriptive matrix interaction lies inside the confirmation interval?
inside = []; under = []
for (p, s), (mean, se, lo, hi, reps) in inter.items():
    mi = matrix[(s, p + "_h10")] - matrix[(s, p)]
    inside.append(lo <= mi <= hi); under.append((hi - lo) / 2 > abs(mi))
agree_vals = list(agree.values())

# tables
rows = []
for p, pn in POLICIES:
    for h in (50, 10):
        marks = {c["suite"]: c for c in criterion if c["policy"] == p}
        cells = []
        for s, _ in SUITES:
            txt = cell(*pooled[(p, h, s)][::1][:1], *pooled[(p, h, s)][2:])
            c = marks.get(s)
            if h == 50 and c is not None and c["tested"]:
                txt = txt + (r"$^{\checkmark}$" if c["met"] else r"$^{\times}$")
            cells.append(txt)
        rows.append(" & ".join([pn + " ($h=%d$)" % h] + cells) + r" \\")
conf = ("% Generated by scripts/build_pairedrng_table.py from source_snapshots/pairedrng_analysis.md. Edit the source, not this file.\n"
        r"\begin{tabular}{lcccc}" "\n" r"\toprule" "\n"
        "Policy & " + " & ".join(n for _, n in SUITES) + r" \\" "\n" r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
(ROOT / "tables" / "pairedrng_confirmation.tex").write_text(conf)
rows = []
for p, pn in POLICIES:
    rows.append(" & ".join([pn] + [cell(inter[(p, s)][0], inter[(p, s)][2], inter[(p, s)][3]) for s, _ in SUITES]) + r" \\")
itab = ("% Generated by scripts/build_pairedrng_table.py from source_snapshots/pairedrng_analysis.md. Edit the source, not this file.\n"
        r"\begin{tabular}{lcccc}" "\n" r"\toprule" "\n"
        "Policy & " + " & ".join(n for _, n in SUITES) + r" \\" "\n" r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
(ROOT / "tables" / "pairedrng_interaction.tex").write_text(itab)

# macros
mac = {}
key = {"pi0": "PiZero", "pi05": "PiFive", "smolvla": "Smol", "smolvla_plus": "SmolPlus"}
for (p, h), (mean, se, lo, hi) in over_suites.items():
    tag = key[p] + ("Fifty" if h == 50 else "Ten")
    mac["PRPooled" + tag] = sgn(mean); mac["PRPooled" + tag + "CI"] = "[%s, %s]" % (sgn(lo), sgn(hi))
mac["PRInteractionExcluding"] = str(len(i_excl)); mac["PRInteractionCells"] = str(len(inter))
mac["PRInteractionHalfMin"] = "%.0f" % min(i_half); mac["PRInteractionHalfMax"] = "%.0f" % max(i_half)
mac["PRInteractionMaxAbs"] = sgn(i_maxabs[1][0]); mac["PRInteractionMaxAbsCI"] = "[%s, %s]" % (sgn(i_maxabs[1][2]), sgn(i_maxabs[1][3]))
mac["PRInteractionMaxAbsWho"] = NAME[i_maxabs[0][0]] + " on " + dict(SUITES)[i_maxabs[0][1]]
mac["PRCriterionTested"] = str(len(tested)); mac["PRCriterionMet"] = str(len(met))
mac["PRCriterionVerdict"] = "met in all" if len(met) == len(tested) else "met in %d of the" % len(met)
mac["PRMatrixInside"] = str(sum(inside)); mac["PRUnderpowered"] = str(sum(under)); mac["PRAgreeMin"] = "%.0f" % min(agree_vals); mac["PRAgreeMax"] = "%.0f" % max(agree_vals)
mac["PRCells"] = str(2 * len(percell)); mac["PREpisodes"] = "{:,}".format(2 * sum(v["n"] for v in percell.values()))  # each row pairs two cells (shipped, repaired)
for p, _ in POLICIES:
    for s, sn in SUITES:
        mean, se, lo, hi = pooled[(p, 50, s)]
        mac["PRFifty" + key[p] + sn] = sgn(mean); mac["PRFifty" + key[p] + sn + "CI"] = "[%s, %s]" % (sgn(lo), sgn(hi))
        mean, se, lo, hi, reps = inter[(p, s)]
        mac["PRInter" + key[p] + sn] = sgn(mean); mac["PRInter" + key[p] + sn + "CI"] = "[%s, %s]" % (sgn(lo), sgn(hi))
(ROOT / "tables" / "pairedrng_numbers.tex").write_text(
    "% Generated by scripts/build_pairedrng_table.py from source_snapshots/pairedrng_analysis.md.\n"
    + "".join("\\newcommand{\\%s}{%s}\n" % (k, v) for k, v in mac.items()))
(ROOT / "data" / "pairedrng_analysis.json").write_text(json.dumps(dict(
    pooled={"%s|%d|%s" % k: v for k, v in pooled.items()}, over_suites={"%s|%d" % k: v for k, v in over_suites.items()},
    interaction={"%s|%s" % k: v for k, v in inter.items()}, agreement={"%s|%d|%s|%s" % k: v for k, v in agree.items()},
    criterion=criterion, per_cell={"%s|%d|%s|%d" % k: v for k, v in percell.items()}), indent=1) + "\n")
print("criterion: tested", len(tested), "met", len(met), "| I intervals excluding zero:", len(i_excl), "of", len(inter),
      "| half-widths %.1f..%.1f" % (min(i_half), max(i_half)), "| matrix I inside confirmation interval:", sum(inside), "/", len(inside), "| half-width > |matrix I|:", sum(under),
      "| agreement %.1f..%.1f" % (min(agree_vals), max(agree_vals)), "| cells", 2 * len(percell), "episodes", 2 * sum(v["n"] for v in percell.values()))
for c in criterion:
    print("  %-13s %-15s matrix %+6.1f  confirmation %+6.1f [%+.1f, %+.1f]  %s" % (c["policy"], c["suite"], c["matrix"], c["confirmation"], c["lo"], c["hi"], "TESTED " + ("met" if c["met"] else "FAILED") if c["tested"] else "within 5"))
