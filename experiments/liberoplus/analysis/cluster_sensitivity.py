#!/usr/bin/env python3
"""Does treating the 10,030 perturbation instances as independent samples change the comparison
result?

The instances are not independent: each is a perturbation of one of forty base tasks, so instances
sharing a base task share its difficulty. The ordering map resamples instances. This script
recomputes the same pairwise contrast K_ij with the resampling unit moved up to the base task, which
is the unit an objection would demand, and reports whether any conclusion changes.

K_ij = [S_i - S_j](repaired) - [S_i - S_j](original), over the 45 pairs of the ten policies, per
suite. The instance bootstrap draws instances with replacement; the cluster bootstrap draws base
tasks with replacement and takes every instance of a drawn task. Both use one draw shared by all
policies and both conditions, so the pairing is preserved. B = 2,000, matching the ordering map.

    python3 cluster_sensitivity.py --tables-dir DIR --labels-dir DIR --ordering-map ordering_map.json --out-dir DIR

Input: eval_table_libero_plus_<suite>.csv, the folded per-instance outcomes, with columns `instance`,
`<policy>` (original arm) and `<policy>_cleanlang` (repaired arm); labels_<suite>.csv for the base
task of each instance; and the ordering map (build_ordering_map.py) for the instance-level column.
Writes cluster_sensitivity.json and cluster_sensitivity.tex to --out-dir.
"""
import argparse
import csv
import json
import os
import random
from pathlib import Path

SUITES = [("libero_object", "Object"), ("libero_spatial", "Spatial"), ("libero_goal", "Goal"), ("libero_10", "Long")]
POLICIES = ["pi0", "pi05", "smolvla", "smolvla_plus", "vlajepa", "molmoact2", "evo1", "xvla", "oft", "oftplus_sii"]
B = 2000
SEED = 20260916


def base_task(name):
    """The base task a label belongs to.

    LIBERO-Goal labels every base task twice, once plain and once with a `_moved` suffix for the
    variants that displace the scene. They are the same base task and share its difficulty, which
    is the whole reason for clustering on it. Keying on the raw label would give Goal twenty
    resampling units where the suite has ten, and narrower cluster intervals than this analysis
    is supposed to produce. The other three suites are unaffected: their labels are already the
    ten base tasks.
    """
    return name[:-6] if name.endswith("_moved") else name


def load(suite, tables_dir, labels_dir):
    rows = list(csv.DictReader(open(Path(tables_dir) / ("eval_table_libero_plus_%s.csv" % suite))))
    task = {int(r["instance"]): base_task(r["task"])
            for r in csv.DictReader(open(Path(labels_dir) / ("labels_%s.csv" % suite)))}
    # Forty base tasks in four suites. If a suite stops having ten, the analysis and the population
    # have drifted apart and the run should stop rather than quietly resample more.
    if len(set(task.values())) != 10:
        raise SystemExit("%s has %d base tasks after normalisation, expected 10"
                         % (suite, len(set(task.values()))))
    keep, base = [], []
    for r in rows:
        i = int(r["instance"])
        if i not in task:
            continue
        # Pairwise complete, which is the rule the ordering map uses: a pair is evaluated on the
        # instances where both of its policies have outcomes. Dropping an instance because some
        # third policy is missing would change the population.
        rec = {}
        for p in POLICIES:
            a, b = r.get(p), r.get(p + "_cleanlang")
            rec[p] = (int(a), int(b)) if a in ("0", "1") and b in ("0", "1") else None
        if any(v is not None for v in rec.values()):
            keep.append(rec)
            base.append(task[i])
    return keep, base


def stats_of(draw, data):
    """Per-pair D_ij under each condition and K_ij, on one resample of row indices."""
    n = len(draw)
    out = {}
    for x in range(len(POLICIES)):
        for y in range(x + 1, len(POLICIES)):
            i, j = POLICIES[x], POLICIES[y]
            # Each pair is scored on the instances in this draw where both of its policies have an
            # outcome, so the pair's population does not depend on the other eight.
            ti = [0, 0]; tj = [0, 0]; m = 0
            for idx in draw:
                a, b = data[idx][i], data[idx][j]
                if a is None or b is None:
                    continue
                ti[0] += a[0]; ti[1] += a[1]; tj[0] += b[0]; tj[1] += b[1]; m += 1
            if not m:
                continue
            d0 = 100.0 * (ti[0] - tj[0]) / m
            d1 = 100.0 * (ti[1] - tj[1]) / m
            out[i + "|" + j] = (d1 - d0, d0, d1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    work = os.environ.get("WORK_ROOT")
    results = os.path.join(work, "results") if work else None
    ap.add_argument("--tables-dir", default=results, required=not results, help="eval_table_libero_plus_<suite>.csv (default $WORK_ROOT/results)")
    ap.add_argument("--labels-dir", default=results, required=not results, help="labels_<suite>.csv (default $WORK_ROOT/results)")
    ap.add_argument("--ordering-map", default=os.path.join(results, "ordering_map.json") if results else None, required=not results,
                    help="ordering_map.json from build_ordering_map.py (default $WORK_ROOT/results/ordering_map.json)")
    ap.add_argument("--out-dir", default=results, required=not results, help="output directory (default $WORK_ROOT/results)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # The instance-level column is the ordering map's own result, not a second bootstrap of the same
    # quantity: two bootstraps of one quantity differ near the resolution boundary, and a paper
    # cannot print both.
    order_map = json.loads(Path(args.ordering_map).read_text())["pairs"]

    report, summary = {}, []
    for suite, label in SUITES:
        data, base = load(suite, args.tables_dir, args.labels_dir)
        n = len(data)
        by_task = {}
        for idx, t in enumerate(base):
            by_task.setdefault(t, []).append(idx)
        tasks = sorted(by_task)
        point = stats_of(list(range(n)), data)

        # Only the clustered draw is computed here; the instance-level column comes from the map.
        rng = random.Random(SEED)
        draws = {"cluster": []}
        for _ in range(B):
            picked = [rng.choice(tasks) for _ in range(len(tasks))]
            idxs = [i for t in picked for i in by_task[t]]
            draws["cluster"].append(stats_of(idxs, data))

        omap = order_map[suite]
        per_pair = {}
        for pid in point:
            i, j = pid.split("|")
            src = omap.get(pid) or omap.get(j + "|" + i)
            if src is None:
                raise SystemExit("%s: pair %s is not in the ordering map" % (suite, pid))
            row = {"point": round(point[pid][0], 2),
                   "instance": {"lo": src["K"]["lo"], "hi": src["K"]["hi"],
                                "resolved": src["K"]["state"] != "unresolved",
                                "reversal": bool(src["reversal"]), "n": src["n"],
                                "source": "ordering map"}}
            ks = sorted(d[pid][0] for d in draws["cluster"])
            lo, hi = ks[int(0.025 * B)], ks[int(0.975 * B) - 1]
            ent = {"lo": round(lo, 2), "hi": round(hi, 2), "resolved": bool(lo > 0 or hi < 0)}
            sign = []
            for c in (1, 2):
                ds = sorted(d[pid][c] for d in draws["cluster"])
                a, b = ds[int(0.025 * B)], ds[int(0.975 * B) - 1]
                sign.append(1 if a > 0 else (-1 if b < 0 else 0))
            ent["reversal"] = bool(sign[0] and sign[1] and sign[0] != sign[1])
            row["cluster"] = ent
            per_pair[pid] = row
        res_i = sum(1 for r in per_pair.values() if r["instance"]["resolved"])
        res_c = sum(1 for r in per_pair.values() if r["cluster"]["resolved"])
        flips = [p_ for p_, r in per_pair.items() if r["instance"]["resolved"] and not r["cluster"]["resolved"]]
        gains = [p_ for p_, r in per_pair.items() if r["cluster"]["resolved"] and not r["instance"]["resolved"]]
        big = [p_ for p_, r in per_pair.items() if abs(r["point"]) >= 10]
        big_c = [p_ for p_ in big if per_pair[p_]["cluster"]["resolved"]]
        rev_i = sum(1 for r in per_pair.values() if r["instance"]["reversal"])
        rev_c = sum(1 for r in per_pair.values() if r["cluster"]["reversal"])
        width_i = sum(r["instance"]["hi"] - r["instance"]["lo"] for r in per_pair.values()) / len(per_pair)
        width_c = sum(r["cluster"]["hi"] - r["cluster"]["lo"] for r in per_pair.values()) / len(per_pair)
        report[suite] = {"n_instances": n, "n_base_tasks": len(tasks), "pairs": per_pair,
                         "resolved_instance": res_i, "resolved_cluster": res_c,
                         "lost_under_clustering": flips, "gained_under_clustering": gains,
                         "large_pairs": len(big), "large_pairs_resolved_cluster": len(big_c),
                         "reversals_instance": rev_i, "reversals_cluster": rev_c,
                         "mean_width_instance": round(width_i, 2), "mean_width_cluster": round(width_c, 2)}
        summary.append((label, n, len(tasks), res_i, res_c, len(big), len(big_c), rev_i, rev_c, width_i, width_c))
        print("%-8s n=%5d tasks=%2d  K resolved %2d -> %2d | |K|>=10: %2d of which %2d survive | reversals %d -> %d | mean width %.1f -> %.1f"
              % (label, n, len(tasks), res_i, res_c, len(big), len(big_c), rev_i, rev_c, width_i, width_c))

    (out_dir / "cluster_sensitivity.json").write_text(json.dumps(report, indent=1) + "\n")
    rows = [" & ".join([lab, str(nt), "%d / %d" % (ri, rc), "%d / %d" % (nb, nbc), "%d / %d" % (vi, vc), "%.1f / %.1f" % (wi, wc)]) + r" \\"
            for lab, n, nt, ri, rc, nb, nbc, vi, vc, wi, wc in summary]
    (out_dir / "cluster_sensitivity.tex").write_text(
        "% Generated by cluster_sensitivity.py from eval_table_libero_plus_<suite>.csv.\n"
        r"\begin{tabular}{lccccc}" "\n" r"\toprule" "\n"
        r"Suite & Base tasks & $K_{ij}$ excludes 0 & $|K_{ij}|\geq10$, excludes 0 & Reversals & Mean width \\" "\n"
        r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    print("\nEach cell is instance-level / base-task-level. B = %d, one draw shared by all policies and both conditions." % B)


if __name__ == "__main__":
    main()
