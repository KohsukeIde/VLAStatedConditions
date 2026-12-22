#!/usr/bin/env python3
"""Margins between models under each reference model, with intervals that include the selection.

Compares reference and threshold choices: Table 5 (app_threshold)
shows that each model's reference-selected success stays below its standard score under every
reference; this script asks whether the margins BETWEEN models, and their directions, survive a
change of reference and threshold, and puts the selection step inside the bootstrap.

Records: data/pinned/C2_pinned_episodes.jsonl.gz (default horizon, six models) and
C3 + BREADTH_h10 (h=10, the five ranked models), read with the loader of
scripts/build_gap_change_intervals.py (20 initial states x 3 seeds per model, task and condition).

Selection, as in Table 2 and build_app_threshold.py: a reference keeps a translated condition of a
task when its own success there is at least the threshold; a model's reference-selected success is
the mean over the task's kept conditions, averaged over the tasks with a kept condition, tasks
weighted equally. The main selection is VLA-JEPA at its default horizon, used at both horizons.
Each alternative reference is one of the five ranked models at the horizon compared and is left
out of every pair it belongs to.

Intervals resample the initial states of each task (the study's sampling unit, each with its three
seeds), with one draw of state indices per task shared by every condition, by every evaluated model
and by the reference. The reference's kept set is recomputed in every draw, so the interval
includes the uncertainty of selecting conditions from finite reference rollouts. A draw in which
the reference keeps no condition on any task has no value; the script reports how many there were.

Writes tables/app_reference_margins.tex (VLA-JEPA at 75%, with the selection-propagating intervals),
tables/app_reference_margins_{ten,def}.tex (every reference and threshold, point values) and
tables/app_reference_margins_numbers.tex.
"""
import itertools
from pathlib import Path

import numpy as np

import apptbl_common as C
from build_gap_change_intervals import load, STANDARD, STATES, SEEDS

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
THRESHOLDS = (0.50, 0.75, 0.90)
MAIN_TAU = 0.75
MAIN_REF = "VLA-JEPA"
DRAWS, SEED = 10000, 20261106
N = STATES * SEEDS
TASKS = range(10)

# Margins are differences of success fractions over at most a few thousand episodes, so a margin
# smaller than this in magnitude is floating-point residue of an exact tie.
TIE_TOL = 1e-9


def margin_sign(v):
    """-1, 0 or +1, with |v| <= TIE_TOL counted as a tie."""
    return 0 if abs(v) <= TIE_TOL else (1 if v > 0 else -1)


def conditions(data, ref, t):
    return sorted(c for (m, tt, c) in data if m == ref and tt == t and c != STANDARD)


def selected(ref_data, ref, data, models, tau, idx=None):
    """Reference-selected success of each model: point values (idx None) or one value per draw.

    idx[t] is a (draws, STATES) array of resampled state indices for task t."""
    def rate(arr, t):
        return arr.sum() / N if idx is None else arr[idx[t]].sum(axis=1) / N

    num = {p: 0.0 for p in models}
    tasks_kept = 0.0
    for t in TASKS:
        conds = conditions(ref_data, ref, t)
        keep = [np.asarray(rate(ref_data[(ref, t, c)], t) >= tau, dtype=float) for c in conds]
        nkeep = sum(keep)
        has = np.asarray(nkeep > 0, dtype=float)
        safe = np.where(nkeep > 0, nkeep, 1.0)
        tasks_kept = tasks_kept + has
        for p in models:
            f = sum(k * rate(data[(p, t, c)], t) for k, c in zip(keep, conds)) / safe
            num[p] = num[p] + has * f
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {p: np.where(tasks_kept > 0, num[p] / np.where(tasks_kept > 0, tasks_kept, 1.0), np.nan)
               for p in models}
    return out, tasks_kept


def standard(data, models, idx=None):
    out = {}
    for p in models:
        v = 0.0
        for t in TASKS:
            arr = data[(p, t, STANDARD)]
            v = v + (arr.sum() / N if idx is None else arr[idx[t]].sum(axis=1) / N)
        out[p] = v / len(TASKS)
    return out


def ci(draws):
    good = draws[~np.isnan(draws)]
    return np.percentile(good, 2.5), np.percentile(good, 97.5)


def main():
    ep_def = load(["C2_pinned_episodes.jsonl.gz"], "state_default")
    ep_ten = load(["C3_pinned_episodes.jsonl.gz", "BREADTH_h10_pinned_episodes.jsonl.gz"], "state_h10")
    rng = np.random.default_rng(SEED)
    idx = {t: rng.integers(0, STATES, size=(DRAWS, STATES)) for t in TASKS}
    models = C.RANKED5
    pairs = list(itertools.combinations(models, 2))

    # The h=10 point values must be Table 2's (data/horizon_support.json via build_app_threshold).
    main_ten, _ = selected(ep_def, MAIN_REF, ep_ten, models, MAIN_TAU)
    if abs(100 * (main_ten["X-VLA"] - main_ten["pi0.5"]) + 67.34) > 0.05:
        raise SystemExit("h=10 X-VLA minus pi0.5 is %.2f, not Table 2's -67.3"
                         % (100 * (main_ten["X-VLA"] - main_ten["pi0.5"])))

    setting = {"Def": ep_def, "Ten": ep_ten}
    result = {}       # (label, ref, tau) -> {pair: (point, lo, hi)} and kept tasks
    empty_draws = {}
    for label, data in setting.items():
        refs = [(MAIN_REF, ep_def)] + [(r, data) for r in models]
        for (ref, ref_data), tau in itertools.product(refs, THRESHOLDS):
            ms = [p for p in models if p != ref]
            point, kept = selected(ref_data, ref, data, ms, tau)
            if kept == 0:
                result[(label, ref, tau)] = (None, 0)
                continue
            boot, kept_b = selected(ref_data, ref, data, ms, tau, idx)
            empty_draws[(label, ref, tau)] = int(np.sum(kept_b == 0))
            vals = {}
            for a, b in pairs:
                if ref in (a, b):
                    continue
                lo, hi = ci(boot[a] - boot[b])
                vals[(a, b)] = (point[a] - point[b], lo, hi)
            result[(label, ref, tau)] = (vals, int(kept))

    # Agreement with the main selection (VLA-JEPA, 75%) at the same horizon.
    agree = {}
    for label in setting:
        main_vals = result[(label, MAIN_REF, MAIN_TAU)][0]
        cells = same = flips = ties = same_sig = 0
        for (lab, ref, tau), (vals, kept) in result.items():
            if lab != label or vals is None or (ref, tau) == (MAIN_REF, MAIN_TAU):
                continue
            for pair, (v, lo, hi) in vals.items():
                s, s0 = margin_sign(v), margin_sign(main_vals[pair][0])
                cells += 1
                if s == 0:
                    ties += 1
                elif s == s0:
                    same += 1
                    if lo > 0 or hi < 0:
                        same_sig += 1
                else:
                    flips += 1
        assert cells == same + flips + ties
        agree[label] = (cells, same, flips, same_sig, ties)

    # Pairs the standard score cannot order at h=10 (interval contains zero) that the main
    # reference-selected margin orders.
    std_pt = standard(ep_ten, models)
    std_b = standard(ep_ten, models, idx)
    main_b, _ = selected(ep_def, MAIN_REF, ep_ten, models, MAIN_TAU, idx)
    unresolved = resolved = 0
    for a, b in pairs:
        slo, shi = ci(std_b[a] - std_b[b])
        flo, fhi = ci(main_b[a] - main_b[b])
        if slo <= 0 <= shi:
            unresolved += 1
            if flo > 0 or fhi < 0:
                resolved += 1

    def cell(label, ref, pair, tau=MAIN_TAU):
        vals, kept = result[(label, ref, tau)]
        if vals is None or pair not in vals:
            return "--"
        return C.spct(vals[pair][0])

    main_rows = []
    for a, b in pairs:
        main_rows.append(" & ".join(["%s $-$ %s" % (C.NAME[a], C.NAME[b])] +
                                    [C.valci(*result[(label, MAIN_REF, MAIN_TAU)][0][(a, b)]) for label in ("Ten", "Def")]) + r" \\")
    main_rows.append(" & ".join(["Tasks kept"] + ["%d" % result[(label, MAIN_REF, MAIN_TAU)][1] for label in ("Ten", "Def")]) + r" \\")

    header = ("% Generated by scripts/build_reference_margins.py from "
              "data/pinned/{C2,C3,BREADTH_h10}_pinned_episodes.jsonl.gz.\n")
    (ROOT / "tables" / "app_reference_margins.tex").write_text(header + "\n".join([
        r"\begin{tabular}{@{}lcc@{}}",
        r"\toprule",
        r"Pair & $h=10$ & Default $h$ \\",
        r"\midrule",
        *main_rows,
        r"\bottomrule",
        r"\end{tabular}"]) + "\n")

    def all_refs(label, title):
        out = []
        for i, tau in enumerate(THRESHOLDS):
            if i:
                out.append(r"\midrule")
            out.append(r"\multicolumn{7}{@{}l}{\textit{%s, threshold %d\%%}} \\" % (title, round(100 * tau)))
            for a, b in pairs:
                line = ["%s $-$ %s" % (C.NAME[a], C.NAME[b])] + [cell(label, r, (a, b), tau) for r in [MAIN_REF] + models]
                out.append(" & ".join(line) + r" \\")
            out.append(" & ".join(["Tasks kept"] + ["%d" % result[(label, r, tau)][1] for r in [MAIN_REF] + models]) + r" \\")
        return out

    for label, title, name in (("Ten", r"$h=10$", "app_reference_margins_ten.tex"),
                               ("Def", r"Default $h$", "app_reference_margins_def.tex")):
        (ROOT / "tables" / name).write_text(header + "\n".join([
            r"\begin{tabular}{@{}lcccccc@{}}",
            r"\toprule",
            r"& \multicolumn{6}{c}{Reference} \\",
            r"\cmidrule(lr){2-7}",
            r"Pair & VLA-JEPA & %s \\" % " & ".join(C.NAME[r] for r in models),
            r"\midrule",
            *all_refs(label, title),
            r"\bottomrule",
            r"\end{tabular}"]) + "\n")

    # pi0.5 minus X-VLA at h=10 under every reference and threshold that keeps at least three tasks.
    px = [vals[("pi0.5", "X-VLA")][0] for (lab, ref, tau), (vals, kept) in result.items()
          if lab == "Ten" and vals is not None and kept >= 3 and ("pi0.5", "X-VLA") in vals]

    xp = result[("Ten", MAIN_REF, MAIN_TAU)][0][("pi0.5", "X-VLA")]
    macros = {
        "RefMarginCellsTen": "%d" % agree["Ten"][0],
        "RefMarginSameTen": "%d" % agree["Ten"][1],
        "RefMarginFlipsTen": "%d" % agree["Ten"][2],
        "RefMarginSameSigTen": "%d" % agree["Ten"][3],
        "RefMarginTiesTen": "%d" % agree["Ten"][4],
        "RefMarginCellsDef": "%d" % agree["Def"][0],
        "RefMarginSameDef": "%d" % agree["Def"][1],
        "RefMarginFlipsDef": "%d" % agree["Def"][2],
        "RefMarginSameSigDef": "%d" % agree["Def"][3],
        "RefMarginTiesDef": "%d" % agree["Def"][4],
        "SelPropPiXvlaLo": "%.1f" % (100 * C.three(xp[1])),
        "SelPropPiXvlaHi": "%.1f" % (100 * C.three(xp[2])),
        "StdUnresolvedPairsTen": "%d" % unresolved,
        "SelResolvedPairsTen": "%d" % resolved,
        "SelPropDraws": "{,}".join([str(DRAWS)[:-3], str(DRAWS)[-3:]]),
        "RefPiXvlaMinThree": "%.1f" % (100 * C.three(min(px))),
        "RefPiXvlaMaxThree": "%.1f" % (100 * C.three(max(px))),
    }
    (ROOT / "tables" / "app_reference_margins_numbers.tex").write_text(
        "% Generated by scripts/build_reference_margins.py.\n"
        + "".join(r"\newcommand{\%s}{%s}" % kv + "\n" for kv in macros.items()))

    for key in sorted(result, key=str):
        vals, kept = result[key]
        if vals is None:
            print(key, "keeps no condition")
            continue
        print(key, "tasks", kept, "empty draws", empty_draws[key])
        for pair, (v, lo, hi) in vals.items():
            print("   %-10s - %-10s %+6.1f [%+6.1f, %+6.1f]" % (pair[0], pair[1], 100 * v, 100 * lo, 100 * hi))
    print("agreement with VLA-JEPA 75%% (cells, same sign, flips, same sign and interval excludes 0, ties):", agree)
    print("h=10 pairs the standard score cannot order: %d; ordered by the main selected margin: %d"
          % (unresolved, resolved))


if __name__ == "__main__":
    main()
