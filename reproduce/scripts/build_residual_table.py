#!/usr/bin/env python3
"""One place that fixes what each best-offset residual is computed over.

The paper quotes a residual for each of the three changes, and until now each was computed over a
different population on a different benchmark, with the figure caption calling all three
"LIBERO-Object". The support field is measured on vanilla LIBERO's shipped initial states; the
instruction and horizon studies are measured on the LIBERO-Plus perturbation instances; and the
horizon study also exists on vanilla LIBERO at 500 episodes per endpoint. Those are three different
populations and the reader cannot tell them apart from a number alone.

This table states, for every residual the paper reports, the intervention, the benchmark, how many
policies it covers, and its value per suite. It also carries the instruction residual with the two
SmolVLA variants removed, which answers the obvious question about whether the paper rests on two
unusual policies: the instruction residual collapses without them, and the support and horizon
residuals do not.

The residual is half the range of the per-policy changes, which is the smallest value the best
shared offset can leave. Writes tables/residuals.tex and tables/residual_numbers.tex.
"""
import collections
import json
from pathlib import Path

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
SHOW = ["Object", "Spatial", "Goal", "Long"]
PAIR = {"smolvla", "smolvla_plus", "SmolVLA", "SmolVLA+"}
# The five policies all three diagnostics reach. The hero figure plots these and only these, so the
# residual it annotates is the one computed over this set, not over whichever policies a single
# change happened to cover.
CORE = {"pi0", "pi05", "pi0.5", "smolvla", "SmolVLA", "smolvla_plus", "SmolVLA+", "xvla", "X-VLA"}


def load(name):
    return json.loads((ROOT / "data" / name).read_text())


def residual(values):
    return (max(values) - min(values)) / 2 if len(values) > 1 else None


def support_rows():
    per = collections.defaultdict(list)
    for r in load("off_support.json"):
        if r["policy"] != "VLA-JEPA":
            per[r["policy"]].append(r)
    full = {k: v for k, v in per.items() if len(v) >= 10}
    at_default = [100.0 * (sum(x["field"] for x in v) - sum(x["bench"] for x in v)) / len(v)
                  for v in full.values()]
    rows = [("evaluated states", "vanilla", len(full), {"libero_object": residual(at_default)})]

    hs = load("horizon_support.json")
    pol = [k for k in hs if k != "excluded_tasks"]
    if pol:
        at_ten = [100.0 * (hs[p]["summary"]["field10"] - hs[p]["summary"]["bench10"]) for p in pol]
        rows.append(("evaluated states, horizon set to 10", "vanilla", len(pol),
                     {"libero_object": residual(at_ten)}))
    return rows


def instruction_rows():
    eff = {(r["suite"], r["policy"]): r["delta_pp"]
           for r in load("instruction_effects.json") + load("oft_author_update.json")
           if not r["policy"].endswith("_h10")}
    out = []
    for label, drop, keep in (("instruction given", set(), None),
                              ("instruction given, shared five", set(), CORE),
                              ("instruction given, without the SmolVLA pair", PAIR, None)):
        cells, n = {}, 0
        for s in SUITES:
            v = [d for (su, p), d in eff.items()
                 if su == s and p not in drop and (keep is None or p in keep)]
            n = max(n, len(v))
            cells[s] = residual(v)
        out.append((label, "LIBERO-Plus", n, cells))
    return out


def horizon_rows():
    out = []
    e0 = load("e0_calibration.json")
    base = {(r["policy"], r["suite"]): r["success_pct"] for r in e0 if r["condition"] == "released"}
    van = collections.defaultdict(list)
    pol = set()
    for r in e0:
        if r["condition"] == "h10" and (r["policy"], r["suite"]) in base:
            van[r["suite"]].append(r["success_pct"] - base[(r["policy"], r["suite"])])
            pol.add(r["policy"])
    if van:
        out.append(("actions executed", "vanilla", len(pol),
                    {s: residual(van[s]) for s in SUITES if s in van}))
        core_van = collections.defaultdict(list)
        for r in e0:
            if (r["condition"] == "h10" and (r["policy"], r["suite"]) in base
                    and r["policy"] in CORE):
                core_van[r["suite"]].append(r["success_pct"] - base[(r["policy"], r["suite"])])
        out.append(("actions executed, shared five, vanilla", "vanilla",
                    len({p for p in pol if p in CORE}),
                    {s: residual(core_van[s]) for s in SUITES if s in core_van}))
    hz = {(r["suite"], r["policy"]): r["delta_pp"] for r in load("plus_horizon_effects.json")}
    out.append(("actions executed", "LIBERO-Plus", len({p for _, p in hz}),
                {s: residual([d for (su, p), d in hz.items() if su == s]) for s in SUITES}))
    out.append(("actions executed, shared five", "LIBERO-Plus",
                len({p for _, p in hz if p in CORE}),
                {s: residual([d for (su, p), d in hz.items() if su == s and p in CORE])
                 for s in SUITES}))
    return out


def main():
    rows = support_rows() + instruction_rows() + horizon_rows()
    lines = []
    for label, bench, n, cells in rows:
        cs = []
        for s in SUITES:
            v = cells.get(s)
            cs.append("--" if v is None else "%.1f" % v)
        lines.append(" & ".join([label, bench, str(n)] + cs) + r" \\")
    (ROOT / "tables" / "residuals.tex").write_text(
        "% Generated by scripts/build_residual_table.py.\n"
        r"\begin{tabular}{llcrrrr}" "\n" r"\toprule" "\n"
        r"Change & Benchmark & Policies & " + " & ".join(SHOW) + r" \\" "\n"
        r"\midrule" "\n" + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")

    ins = next(c for l, b, n, c in rows if l == "instruction given")
    nos = next(c for l, b, n, c in rows if l.endswith("without the SmolVLA pair"))
    # The three numbers the abstract, the introduction, the interpretation and the hero figure all
    # quote, each over the five policies every diagnostic reaches.
    core = {
        "Support": next(c for l, b, n, c in rows if l == "evaluated states")["libero_object"],
        # 09-26 : Section 4.4 summarizes the state study at its main setting, h = 10.
        "SupportTen": next(c for l, b, n, c in rows if l == "evaluated states, horizon set to 10")["libero_object"],
        "Instr": next(c for l, b, n, c in rows if l == "instruction given, shared five")["libero_object"],
        "Horizon": next(c for l, b, n, c in rows if l == "actions executed, shared five, vanilla")["libero_object"],
    }
    macros = [
        r"\newcommand{\ResInstrNoSmolMax}{%.1f}" % max(v for v in nos.values() if v is not None),
        r"\newcommand{\ResInstrMax}{%.1f}" % max(v for v in ins.values() if v is not None),
    ] + [r"\newcommand{\ResCore%s}{%.1f}" % (k, v) for k, v in core.items()]
    (ROOT / "tables" / "residual_numbers.tex").write_text(
        "% Generated by scripts/build_residual_table.py.\n" + "\n".join(macros) + "\n")

    for label, bench, n, cells in rows:
        print("%-44s %-12s n=%2d  %s" % (label, bench, n,
              "  ".join("%5s" % ("--" if cells.get(s) is None else "%.1f" % cells[s]) for s in SUITES)))


if __name__ == "__main__":
    main()
