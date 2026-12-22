#!/usr/bin/env python3
"""Analyze all five zero-update deployment-time counterfactuals at horizon 5.

This new entry point implements --mode zero-update without changing the parent
analyzer. No training-seed resampling, missing-condition fallback, bench fallback,
smoke campaigns, pooled-task inference, or outcome-dependent interpretation.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "analysis"))

from analyze_basestats_ft import (
    read_masks, read_rows, inventory, harvest_checked, checked_block,
    merged_bench_block, sha256, DataError, CELLS6, FIELD_SEEDS, TOPUP_SEEDS, interval_text,
)
from bootstrap_utils import SharedOutcomeResamplingPlan, draw_evaluation_plan, percentile_interval
from phase1_stats import BENCH, boot_p, stat_mean

CONDITIONS = ("Z00", "Z10", "Z01", "Z11", "Z00rot0")
METRICS = ("B", "F_ref", "F_all6")
BENCH_SEEDS = FIELD_SEEDS + TOPUP_SEEDS
INTERACTION = "Z11 - Z10 - Z01 + Z00"
INTERVAL_METHOD = "percentile 2.5/97.5 (bootstrap_utils.percentile_interval)"
P_METHOD = "two-sided sign inversion floored at 1/(n+1) (phase1_stats.boot_p)"


def policies(task):
    return {"Z00": "pi05_libero_ckpt", "Z10": f"zu_ckpts_t{task}_Z10",
            "Z01": f"zu_ckpts_t{task}_Z01", "Z11": f"zu_ckpts_t{task}_Z11",
            "Z00rot0": "zu_ckpts_Z00rot0"}


def policy_paths(task):
    return ["pi05_libero_ckpt", f"zu_ckpts/t{task}_Z10", f"zu_ckpts/t{task}_Z01",
            f"zu_ckpts/t{task}_Z11", "zu_ckpts/Z00rot0"]


def make_specs(args):
    specs, wanted, required = [], {}, set()
    for task in args.tasks:
        for horizon in args.horizons:
            tags = {name: getattr(args, name).format(t=task, h=horizon) for name in ("field_tag", "bench_tag")}
            for tag in tags.values():
                if not tag or "/" in tag or "\\" in tag or "zusmoke_" in tag or tag in (".", ".."):
                    raise DataError(f"campaign configuration block task={task} h={horizon}: forbidden tag {tag!r}")
                if tag in wanted:
                    raise DataError(f"campaign configuration block task={task} h={horizon}: repeated tag {tag}")
                wanted[tag] = set(policies(task).values())
            spec = {"task": task, "horizon": horizon, "tags": tags, "policies": policies(task)}
            specs.append(spec)
            for policy in spec["policies"].values():
                required.update((tags["field_tag"], policy, seed, *cell) for seed in FIELD_SEEDS for cell in CELLS6)
                required.update((tags["bench_tag"], policy, seed, *BENCH) for seed in TOPUP_SEEDS)
    return specs, wanted, required


def campaign_manifests(root, specs):
    receipts = []
    for spec in specs:
        for tag in spec["tags"].values():
            path = root / f"results_{tag}/MANIFEST.json"
            try:
                document = json.loads(path.read_text())
            except (OSError, ValueError) as exc:
                raise DataError(f"campaign={tag} manifest block {path}: {exc}") from exc
            if document.get("n_action_steps") != "5" or document.get("policies") != policy_paths(spec["task"]):
                raise DataError(f"campaign={tag} manifest block: expected n_action_steps='5' and policies="
                                f"{policy_paths(spec['task'])!r}, got {document!r}")
            receipts.append({"campaign": tag, "path": str(path), "sha256": sha256(path),
                             "n_action_steps": "5", "policies": document["policies"]})
    return receipts


def blocks_for_task(data, spec):
    field, bench = spec["tags"]["field_tag"], spec["tags"]["bench_tag"]
    return {condition: {
        "field": checked_block(data, field, policy, FIELD_SEEDS, CELLS6),
        "bench": merged_bench_block(data, field, bench, policy, BENCH_SEEDS),
    } for condition, policy in spec["policies"].items()}


def estimates(blocks, ref_cells, context, field_plan=None, bench_plan=None):
    values = {}
    for condition in CONDITIONS:
        block = blocks[condition]
        values[condition] = {
            "B": stat_mean(block["bench"], (BENCH,), bench_plan),
            "F_ref": stat_mean(block["field"], ref_cells, field_plan),
            "F_all6": stat_mean(block["field"], CELLS6, field_plan),
        }
        for metric, value in values[condition].items():
            if value is None or not np.isfinite(value):
                raise DataError(f"{context} condition={condition} metric={metric}: missing/nonfinite value; replicate refused")
    return values


def contrasts(values):
    result = {}
    for metric in ("B", "F_ref"):
        result[metric] = {f"{c} - Z00": values[c][metric] - values["Z00"][metric] for c in CONDITIONS[1:]}
        result[metric][INTERACTION] = (values["Z11"][metric] - values["Z10"][metric]
                                        - values["Z01"][metric] + values["Z00"][metric])
    return result


def analyze_task(data, spec, ref_cells, rng, replicates):
    task, horizon = spec["task"], spec["horizon"]
    context = f"task={task} h={horizon} campaigns={spec['tags']}"
    blocks = blocks_for_task(data, spec)
    point = estimates(blocks, ref_cells, context + " point")
    contrast_point = contrasts(point)
    condition_draws = {c: {m: np.empty(replicates) for m in METRICS} for c in CONDITIONS}
    contrast_draws = {m: {name: np.empty(replicates) for name in contrast_point[m]} for m in contrast_point}
    for replicate in range(replicates):
        planner = SharedOutcomeResamplingPlan(rng)
        field_plan = draw_evaluation_plan(None, len(FIELD_SEEDS), 20, CELLS6, planner,
                                          f"zero-update/task{task}/h{horizon}/field")
        bench_plan = draw_evaluation_plan(None, len(BENCH_SEEDS), 20, (BENCH,), planner,
                                          f"zero-update/task{task}/h{horizon}/bench")
        values = estimates(blocks, ref_cells, f"{context} replicate={replicate}", field_plan, bench_plan)
        # Compute the interaction inside this replicate, using these same draws.
        replicate_contrasts = contrasts(values)
        for condition in CONDITIONS:
            for metric in METRICS:
                condition_draws[condition][metric][replicate] = values[condition][metric]
        for metric, by_name in replicate_contrasts.items():
            for name, value in by_name.items():
                if not np.isfinite(value):
                    raise DataError(f"{context} replicate={replicate} metric={metric} contrast={name}: nonfinite")
                contrast_draws[metric][name][replicate] = value
    conditions = {c: {
        "policy": spec["policies"][c], "primary": False, "role": "secondary",
        "point": point[c],
        "estimates": {m: {"point": point[c][m], "ci": percentile_interval(condition_draws[c][m]),
                           "primary": False, "role": "secondary"} for m in METRICS},
    } for c in CONDITIONS}
    contrast_results = {}
    for metric, by_name in contrast_point.items():
        contrast_results[metric] = {}
        for name, value in by_name.items():
            primary = metric == "F_ref" and name == "Z11 - Z00"
            contrast_results[metric][name] = {
                "point": value, "ci": percentile_interval(contrast_draws[metric][name]),
                "p": boot_p(contrast_draws[metric][name], value),
                "primary": primary, "role": "primary" if primary else "secondary"}
    return {"task": task, "horizon": horizon, "tags": spec["tags"], "ref_cells": list(ref_cells),
            "conditions": conditions, "contrasts": contrast_results, "valid_replicates": replicates,
            "dropped_replicates": 0, "bench_seeds": list(BENCH_SEEDS),
            "block_completeness": {"conditions": list(CONDITIONS), "field_blocks_per_condition": 18,
                                   "bench_blocks_per_condition": 10, "topup_blocks_per_condition": 7,
                                   "episodes_per_block": 20},
            "intervals": "pointwise", "parent_study": None}


def parent_descriptive(document, task, horizon):
    matches = [r for r in document["results"] if r["task"] == task and r["horizon"] == horizon]
    if len(matches) != 1:
        raise DataError(f"trained-json block task={task} h={horizon}: expected one result, found {len(matches)}")
    arms = matches[0]["arms"]
    values = {}
    for metric in ("B", "F_ref"):
        try:
            base, orig = float(arms["base"]["point"][metric]), float(arms["orig"]["point"][metric])
        except (KeyError, TypeError, ValueError) as exc:
            raise DataError(f"trained-json block task={task} h={horizon} metric={metric}: missing base/orig point") from exc
        if not np.isfinite(base) or not np.isfinite(orig):
            raise DataError(f"trained-json block task={task} h={horizon} metric={metric}: nonfinite point")
        values[metric] = {"base": base, "orig": orig, "original_recipe_total_loss": base - orig}
    return {"label": "trained original-FT loss (parent study, descriptive)",
            "values": values, "combined_with_zero_update": False}


def markdown(report):
    lines = ["# Zero-update diagnostic", "",
             "These are deployment-time counterfactuals on base weights; no hybrid is a recommended setting.", "",
             "The three task results are separate primary results with pointwise 95% intervals. "
             "No familywise or majority-of-tasks claim is made. If tasks are restricted, only the selected "
             "task results are reported; there is no pooled result.", "",
             "For each task, Z11 - Z00 on F_ref is primary; all other estimates and contrasts are secondary. "
             "B and field use separate endpoint bootstrap plans; no joint B-F statement is made. "
             "F_ref uses the fixed reference mask; F_all6 includes all six cells with equal weights.", "",
             "A CI excluding zero establishes direction, not practical size. "
             "A CI including zero does not establish equivalence.", ""]
    if report["metadata"]["quick"]:
        lines += ["Quick analysis: 2,000 replicates; the prescribed full analysis uses 20,000.", ""]
    for result in report["results"]:
        lines += [f"## Task {result['task']}, h={result['horizon']}", "",
                  "| Condition | B [95% CI] | F_ref [95% CI] | F_all6 [95% CI] | B contrast vs Z00 [95% CI] | F_ref contrast vs Z00 [95% CI] |",
                  "|---|---|---|---|---|---|"]
        ctr = result["contrasts"]
        for condition in CONDITIONS:
            row = [condition]
            row.extend(interval_text(result["conditions"][condition]["estimates"][m]) for m in METRICS)
            row.extend("reference" if condition == "Z00" else interval_text(ctr[m][f"{condition} - Z00"])
                       for m in ("B", "F_ref"))
            lines.append("| " + " | ".join(row) + " |")
        parent = result["parent_study"]
        if parent is not None:
            lines += ["", "Trained original-FT loss (parent study, descriptive):", "",
                      "| Endpoint | Parent base | Parent original FT | Original-recipe total loss (base - original FT), descriptive |",
                      "|---|---:|---:|---:|"]
            for metric, values in parent["values"].items():
                lines.append(f"| {metric} | {values['base']:.4f} | {values['orig']:.4f} | "
                             f"{values['original_recipe_total_loss']:+.4f} |")
            lines += ["", "These parent values are descriptive and are not combined with any zero-update statistic; "
                      "no additive decomposition is claimed."]
        f = ctr["F_ref"]
        lines += ["",
                  f"(i) On the base controller, the joint statistics substitution changes F_ref by "
                  f"{interval_text(f['Z11 - Z00'])}; this measures the zero-update effect of the coordinate "
                  "change and does not determine its contribution after training.", "",
                  f"(ii) Holding the other processor at base statistics, the input-side substitution changes F_ref by "
                  f"{interval_text(f['Z10 - Z00'])} and the output-side substitution by "
                  f"{interval_text(f['Z01 - Z00'])}; these are conditional effects and need not sum to the joint "
                  f"effect; the interaction is {interval_text(f[INTERACTION])}.", "",
                  f"(iii) The base controller with decoded rotation commands set to zero changes F_ref by "
                  f"{interval_text(f['Z00rot0 - Z00'])}; this describes that controller only.", "",
                  "(iv) Standard success under the same conditions: " + "; ".join(
                      f"B({c}) - B(Z00) {interval_text(ctr['B'][f'{c} - Z00'])}" for c in CONDITIONS[1:]) + ".", "",
                  "| Endpoint | Contrast | Role | Estimate [95% CI] | p |", "|---|---|---|---|---:|"]
        for metric, by_name in ctr.items():
            for name, estimate in by_name.items():
                lines.append(f"| {metric} | {name} | {estimate['role']} | {interval_text(estimate)} | {estimate['p']:.6g} |")
        lines += ["", f"Valid replicates: {result['valid_replicates']}; dropped: 0. "
                  "B uses seeds 0-9; field uses seeds 0-2; each required block has 20 episodes.", ""]
    meta = report["metadata"]
    lines += ["## Receipt", "", f"Replicates: {meta['replicates']}; seed: {meta['seed']}.",
              f"Interval: {meta['interval']}.", f"p: {meta['p']}.",
              f"Script SHA256: `{meta['script_sha256']}`.", f"Masks SHA256: `{meta['masks_sha256']}`.",
              f"Episode CSV SHA256: `{meta['episodes_csv_sha256']}`.", "",
              *[f"- {note}" for note in meta["module_assumptions"]]]
    return "\n".join(lines) + "\n"


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("zero-update",), default="zero-update")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--tasks", type=int, nargs="+", choices=(0, 5, 8), default=[0, 5, 8])
    parser.add_argument("--horizons", type=int, nargs="+", choices=(5,), default=[5])
    parser.add_argument("--field-tag", default="zu_t{t}_h{h}")
    parser.add_argument("--bench-tag", default="zubench_t{t}_h{h}")
    parser.add_argument("--trained-json", type=Path)
    parser.add_argument("--replicates", type=int, default=20000)
    parser.add_argument("--quick", action="store_true", help="use 2000 replicates, as in the parent analyzer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--episodes-csv", type=Path)
    args = parser.parse_args(argv)
    args.replicates = 2000 if args.quick else args.replicates
    args.episodes_csv = args.episodes_csv or args.out_json.with_name(args.out_json.stem + "_episodes.csv")
    if args.replicates < 1 or args.seed < 0:
        raise DataError("bootstrap configuration block: replicates must be positive and seed nonnegative")
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.horizons)) != len(args.horizons):
        raise DataError("analysis configuration block: duplicate tasks or horizons")
    outputs = [p.resolve() for p in (args.out_json, args.out_md, args.episodes_csv)]
    protected = {p.resolve() for p in Path(__file__).parent.glob("*.py")}
    protected.add((args.root / "results/REFERENCE_MASKS.v1.json").resolve())
    if args.trained_json:
        protected.add(args.trained_json.resolve())
    if len(set(outputs)) != 3 or any(p in protected for p in outputs):
        raise DataError("output configuration block: outputs must be distinct and must not overwrite inputs")
    return args


def main(argv=None):
    try:
        args = parse_args(argv)
        specs, wanted, required = make_specs(args)
        masks, mask_meta = read_masks(args.root, args.tasks)
        # inventory delegates row parsing and slash normalization to read_rows.
        directories, rows, _ = inventory(args.root, wanted)
        # A banked row is a complete 20-episode artifact by construction (run_cert_shard.sh banks a row
        # only when eval_info.json holds exactly NEP episodes); the runner's known teardown abort after
        # "End of eval" leaves exit=134 on a complete measurement, so a nonzero exit is recorded, not
        # refused. Missing artifacts never become rows and are refused by harvest_checked.
        nonzero_exit_rows = [
            {"campaign": key[0], "policy": key[1], "seed": key[2], "cell": list(key[3:]),
             "exit": row["exit"], "source": f"{row['path']}:{row['line']}"}
            for key in sorted(required) for row in rows.get(key, []) if row["exit"] != 0]
        data, row_checks = harvest_checked(required, directories, rows, args.episodes_csv)
        manifest_checks = campaign_manifests(args.root, specs)
        trained = json.loads(args.trained_json.read_text()) if args.trained_json else None
        rng = np.random.default_rng(args.seed)
        results = []
        for spec in specs:
            result = analyze_task(data, spec, masks[spec["task"]], rng, args.replicates)
            if trained is not None:
                result["parent_study"] = parent_descriptive(trained, spec["task"], spec["horizon"])
            results.append(result)
            print(f"ZERO_UPDATE PASS task={spec['task']} h={spec['horizon']} "
                  f"conditions=5 bench_seeds=10 valid_replicates={result['valid_replicates']}", flush=True)
        assumptions = [
            "read_rows normalizes policy '/' to '_'; inventory uses that parser and discovers raw run directories.",
            "harvest_checked checks 20 finite rewards and row success; its canonical harvester uses reward > 0. "
            "Nonzero row exit codes (the runner's teardown abort on complete artifacts) are recorded in "
            "metadata.nonzero_exit_rows, not refused; incomplete artifacts are refused upstream.",
            "checked_block requires 20 binary outcomes; merged_bench_block is always called with all ten seeds.",
            "Cell keys remain string tuples; stat_mean gives cells equal weights. Complete blocks precede its modulo indexing.",
            "One SharedOutcomeResamplingPlan per replicate supplies one field scope and one separate bench scope. "
            "All five conditions share each endpoint's state-index and evaluation-seed-slot vectors; there are no training seeds.",
            "Episode i denotes official initial state i across cells, evaluation seeds and policies under the parent "
            "study's supplied loader identity rule (results/state_maps/); this analyzer does not revalidate those maps.",
            "interval_text formats point/ci dictionaries; parent descriptive values use results[].arms.{base,orig}.point.",
        ]
        metadata = {
            "mode": args.mode, "root": str(args.root.resolve()), "tasks": args.tasks, "horizons": args.horizons,
            "script_sha256": sha256(__file__), "masks_sha256": mask_meta["sha256"], "masks": mask_meta,
            "tags": [{"task": s["task"], "horizon": s["horizon"], **s["tags"]} for s in specs],
            "replicates": args.replicates, "seed": args.seed, "quick": args.quick,
            "interval": INTERVAL_METHOD, "p": P_METHOD,
            "valid_replicates": {f"t{r['task']}_h{r['horizon']}": r["valid_replicates"] for r in results},
            "episodes_csv": str(args.episodes_csv.resolve()), "episodes_csv_sha256": sha256(args.episodes_csv),
            "harvested_blocks": len(required), "module_assumptions": assumptions,
            "trained_json": ({"path": str(args.trained_json.resolve()), "sha256": sha256(args.trained_json)}
                             if args.trained_json else None),
            "inference": "separate task-specific primary results; pointwise intervals; no familywise or majority-of-tasks claim",
        }
        metadata["nonzero_exit_rows"] = nonzero_exit_rows
        report = {"metadata": metadata, "results": results, "row_cross_checks": row_checks,
                  "manifest_checks": manifest_checks}
        for path in (args.out_json, args.out_md):
            path.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        args.out_md.write_text(markdown(report))
        print(f"ZERO_UPDATE PASS json={args.out_json} markdown={args.out_md}", flush=True)
        return 0
    except (DataError, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"ZERO_UPDATE ERROR {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
