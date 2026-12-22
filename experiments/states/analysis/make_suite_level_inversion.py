#!/usr/bin/env python3
"""The same ordering question asked of the suite rather than of one task at a time.

The registered analysis contrasts two policies on one task, which is 20 initial states, and its
intervals are wide enough that no reversal survives the correction over the family. LIBERO-Object is
ten tasks, and a reader comparing two policies on the benchmark compares their suite averages, not
their task-0 averages. This asks the ordering question at that level: for each of the ten pairs among
the five ranked policies, is the benchmark order opposite to the reference-reached order, and does
each side's interval exclude zero after correcting over the whole family of ten pairs.

The sampling unit is unchanged. Each replicate draws each task's initial-state ids once, with
replacement, and applies that draw to every cell, evaluation-seed slot and policy, exactly as the
registered analysis does; the suite quantity is then the mean over the ten tasks within the
replicate. Tasks are fixed factors and are never resampled, so this widens the population from one
task's states to the suite's, and does not treat ten tasks as ten draws from a task distribution.

The field is the mean over the cells the reference reaches, per task, averaged over tasks. Those
masks differ between tasks, which is a property of the reference and not of the candidates: every
policy in a pair is scored on the same cells on the same task.

Writes results/suite_level_inversion.{json,md}.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

import certification_data as cd
import make_multitask_certification_table as mt
import make_multitask_sensitivity as ms
import make_state_cluster_inversion as sc
import make_state_cluster_inversion_xvla as xv
from make_inversion_familywise import ALPHA, max_t_critical_value, simultaneous_side_inference

OUT = ("suite_level_inversion.json", "suite_level_inversion.md")


def pooled(per_task, policies):
    """Suite-level benchmark and field means per replicate, as (replicate, policy) arrays."""
    tasks = sorted(per_task, key=int)
    bench = np.mean([per_task[t]["bench"] for t in tasks], axis=0)
    field = np.mean([per_task[t]["field"] for t in tasks], axis=0)
    return bench, field


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=sc.RESULTS_DIR)
    ap.add_argument("--output-dir", type=Path, default=sc.RESULTS_DIR)
    ap.add_argument("--bootstrap-replicates", type=int, default=sc.DEFAULT_BOOTSTRAP_REPLICATES)
    ap.add_argument("--bootstrap-seed", type=int, default=sc.DEFAULT_BOOTSTRAP_SEED)
    args = ap.parse_args(argv)

    rates = xv.load_rate_matrices(args.results_dir / "xvla_support_rows.txt")
    task_paths = mt.default_multitask_paths(args.results_dir)
    source = ms._load_sources(cd.default_input_paths(args.results_dir), task_paths)
    xv.register_policy()
    source = xv.splice(source, rates, args.results_dir / "xvla_support_rows.txt")

    merged = args.output_dir / "_episodes_with_xvla.csv"
    xv.combined_episode_file(args.results_dir / sc.DEFAULT_EPISODES_FILENAME,
                             args.results_dir / "xvla_episodes.csv", merged)
    tensor_info = sc.load_episode_tensors(merged, source)
    merged.unlink()

    tau = sc.build_tau_sensitivity(source)
    per_task = sc.bootstrap_all_tasks(tensor_info["tensors"], tau, args.bootstrap_replicates,
                                      args.bootstrap_seed)
    ranked = list(xv.fw.RANKED_POLICIES)
    order = list(sc.POLICY_ORDER)
    bench, field = pooled(per_task, ranked)

    # Point estimates come from the same matrices the registered analysis reads, not from the
    # bootstrap mean: a percentile interval is centred on the data, not on its own draws.
    tasks = sorted(per_task, key=int)
    point = {}
    for pol in ranked:
        b = np.mean([source["matrices"][t][pol][:, 0].mean() for t in tasks])
        f = []
        for t in tasks:
            idx = [cd.CANONICAL_CELLS.index(c) for c in per_task[t]["cells"]]
            f.append(source["matrices"][t][pol][:, idx].mean())
        point[pol] = (float(b), float(np.mean(f)))

    pairs = list(itertools.combinations(ranked, 2))
    bench_draws = np.empty((args.bootstrap_replicates, len(pairs)))
    field_draws = np.empty((args.bootstrap_replicates, len(pairs)))
    estimates = np.empty((len(pairs), 2))
    for i, (a, b) in enumerate(pairs):
        ia, ib = order.index(a), order.index(b)
        bench_draws[:, i] = bench[:, ia] - bench[:, ib]
        field_draws[:, i] = field[:, ia] - field[:, ib]
        estimates[i] = (point[a][0] - point[b][0], point[a][1] - point[b][1])

    sides = {
        "bench": simultaneous_side_inference(estimates[:, 0], bench_draws, ALPHA),
        "reference_reached_field": simultaneous_side_inference(estimates[:, 1], field_draws, ALPHA),
    }

    rows = []
    for i, (a, b) in enumerate(pairs):
        db, df = float(estimates[i, 0]), float(estimates[i, 1])
        rowwise = {
            "bench": [float(np.percentile(bench_draws[:, i], 2.5)),
                      float(np.percentile(bench_draws[:, i], 97.5))],
            "field": [float(np.percentile(field_draws[:, i], 2.5)),
                      float(np.percentile(field_draws[:, i], 97.5))],
        }
        simo = {k: [float(sides[k]["lower"][i]), float(sides[k]["upper"][i])] for k in sides}
        holm = {k: sides[k]["holm_adjusted_p_values"][i] for k in sides}
        opposed = bool(db * df < 0.0)
        rowwise_both = bool((rowwise["bench"][0] > 0 or rowwise["bench"][1] < 0)
                            and (rowwise["field"][0] > 0 or rowwise["field"][1] < 0))
        simo_both = bool((simo["bench"][0] > 0 or simo["bench"][1] < 0)
                         and (simo["reference_reached_field"][0] > 0
                              or simo["reference_reached_field"][1] < 0))
        rows.append({
            "pair": "%s - %s" % (a, b), "policy_a": a, "policy_b": b,
            "bench_difference": round(db, 6), "field_difference": round(df, 6),
            "bench_rowwise_ci_95": [round(v, 6) for v in rowwise["bench"]],
            "field_rowwise_ci_95": [round(v, 6) for v in rowwise["field"]],
            "bench_simultaneous_ci_95": [round(v, 6) for v in simo["bench"]],
            "field_simultaneous_ci_95": [round(v, 6) for v in simo["reference_reached_field"]],
            "bench_holm_p": round(float(holm["bench"]), 8),
            "field_holm_p": round(float(holm["reference_reached_field"]), 8),
            "point_signs_opposed": opposed,
            "nominal_inversion": bool(opposed and rowwise_both),
            "familywise_survives": bool(opposed and simo_both
                                        and holm["bench"] <= ALPHA
                                        and holm["reference_reached_field"] <= ALPHA),
        })

    payload = {
        "schema": "libero_object_support-suite-level-inversion-v1",
        "metadata": {
            **dict(source["metadata"]),
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "level": "suite (ten LIBERO-Object tasks pooled within each replicate)",
            "ranked_policies": ranked,
            "pairs": len(pairs),
            "sampling_unit": sc.SAMPLING_UNIT,
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_random_seed": args.bootstrap_seed,
            "tasks_are_fixed_factors": True,
            "relation_to_registered": (
                "the registered analysis is per task; this is the same design read at the level a "
                "benchmark user compares at, and is reported beside it rather than in place of it"),
        },
        "point_estimates": {p: {"bench": round(v[0], 6), "field": round(v[1], 6)}
                            for p, v in point.items()},
        "contrasts": rows,
        "summary": {
            "pairs": len(pairs),
            "point_signs_opposed": sum(r["point_signs_opposed"] for r in rows),
            "nominal_inversions": sum(r["nominal_inversion"] for r in rows),
            "familywise_surviving_inversions": sum(r["familywise_survives"] for r in rows),
        },
    }

    out = Path(args.output_dir)
    (out / OUT[0]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    lines = ["# Suite-level ordering contrasts on LIBERO-Object", "",
             "Ten pairs among %d ranked policies, tasks pooled within each replicate, %d replicates."
             % (len(ranked), args.bootstrap_replicates), "",
             "| pair | Delta_B | rowwise 95% | Delta_F | rowwise 95% | opposed | nominal | familywise |",
             "|---|---:|---:|---:|---:|---|---|---|"]
    for r in rows:
        lines.append("| %s | %+.3f | [%+.3f, %+.3f] | %+.3f | [%+.3f, %+.3f] | %s | %s | %s |" % (
            r["pair"], r["bench_difference"], *r["bench_rowwise_ci_95"],
            r["field_difference"], *r["field_rowwise_ci_95"],
            "yes" if r["point_signs_opposed"] else "no",
            "yes" if r["nominal_inversion"] else "no",
            "yes" if r["familywise_survives"] else "no"))
    (out / OUT[1]).write_text("\n".join(lines) + "\n")

    s = payload["summary"]
    print("pairs=%d opposed=%d nominal=%d familywise=%d"
          % (s["pairs"], s["point_signs_opposed"], s["nominal_inversions"],
             s["familywise_surviving_inversions"]))
    for r in rows:
        if r["point_signs_opposed"]:
            print("  %-22s bench %+.3f %s  field %+.3f %s  nominal=%s familywise=%s"
                  % (r["pair"], r["bench_difference"], r["bench_rowwise_ci_95"],
                     r["field_difference"], r["field_rowwise_ci_95"],
                     r["nominal_inversion"], r["familywise_survives"]))
    for name in OUT:
        print("%s: %s" % (name, out / name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
