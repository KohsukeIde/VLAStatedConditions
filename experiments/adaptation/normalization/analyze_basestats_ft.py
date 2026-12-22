#!/usr/bin/env python3
"""Analyze the base-statistics FT control.

Only new campaign outcomes enter estimates. Historical outcomes are checked,
never substituted. Episode i denotes official initial state i, as established
by results/state_maps/. Dependencies: stdlib, numpy and the
local harvest, episode-order, and bootstrap implementations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

# bootstrap_utils, aggregate_o1 and the reference-mask loader live in the sibling analysis
# directory of the adaptation study.
sys.path.append(str(Path(__file__).resolve().parents[1] / "analysis"))

from bootstrap_utils import (
    SharedOutcomeResamplingPlan, draw_evaluation_plan, percentile_interval,
)
from harvest_episodes import DIR_RE, harvest
from phase1_stats import BENCH, OFF, boot_p, load_blocks, stat_mean


ARMS = ("base", "orig", "bs")
CELLS6 = (BENCH,) + OFF
FIELD_SEEDS = (0, 1, 2)
TOPUP_SEEDS = tuple(range(3, 10))
TRAINING_SEEDS = (1, 2, 3)
BIN_HALF = "dF_bs - 0.5 * dF_orig"
BIN_QUARTER = "dF_bs - 0.25 * dF_orig"
CSV_FIELDS = ("campaign", "policy", "seed", "dx", "dy", "episode", "success")
ROW_RE = re.compile(
    r"policy=(?P<policy>\S+)\s+seed=(?P<seed>\d+)\s+"
    r"dx=(?P<dx>\S+)\s+dy=(?P<dy>\S+)\s*\|\s*"
    r"success=(?P<success>\S+)\s*\|\s*exit=(?P<exit>-?\d+)\s*$"
)


class DataError(ValueError):
    """An identified data block fails a required check."""


class MissingArmError(DataError):
    """An entire required arm is absent (exit status 2)."""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def block_name(key):
    campaign, policy, seed, dx, dy = key
    return f"campaign={campaign} policy={policy} seed={seed} cell=({dx},{dy})"


def policies(task, training_seeds=TRAINING_SEEDS):
    prefix = f"outputs_train_pi05_vla_curated_n200_task{task}_ts"
    tail = "_checkpoints_last_pretrained_model"
    return {
        "base": {0: "pi05_libero_ckpt"},
        "orig": {s: f"{prefix}{s}{tail}" for s in training_seeds},
        "bs": {s: f"{prefix}{s}_bs{tail}" for s in training_seeds},
    }


def read_masks(root, tasks):
    path = root / "results/REFERENCE_MASKS.v1.json"
    try:
        from aggregate_o1 import load_reference_masks
    except ImportError:
        load_reference_masks = None
    if load_reference_masks is not None and path.with_suffix(".sha256").is_file():
        try:
            masks = load_reference_masks(path)["masks"]
        except (ValueError, OSError, RuntimeError) as exc:
            raise DataError(f"reference-mask block {path}: {exc}") from exc
        source = "aggregate_o1.load_reference_masks (detached SHA verified)"
    else:
        try:
            payload = json.loads(path.read_text())
            entries = payload["tasks"]
            masks = {t: tuple(tuple(c) for c in entries[str(t)]["mask"]) for t in tasks}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise DataError(f"reference-mask block {path}: invalid or missing derived masks: {exc}") from exc
        source = "tasks.mask (standalone fallback; no detached verification)"
    for task in tasks:
        cells = masks.get(task, ())
        if (len(cells) != json.loads(os.environ.get("PINNED_MASK_SIZES", '{"0": 5, "5": 3, "8": 4}'))[str(task)]
                or len(set(cells)) != len(cells) or not set(cells) <= set(OFF)):
            raise DataError(f"reference-mask block task={task} file={path}: invalid cells {cells}")
    return masks, {"path": str(path), "sha256": sha256(path), "loader": source}


def read_rows(root, campaign, wanted):
    """Keep every matching row, including duplicate receipts and exit codes."""
    rows = {}
    for path in sorted((root / f"results_{campaign}").glob("rows_*.txt")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            label = re.search(r"policy=(\S+)", line)
            if not label or label[1].replace("/", "_") not in wanted:
                continue
            match = ROW_RE.search(line)
            if not match:
                raise DataError(f"campaign={campaign} malformed block receipt {path}:{number}: {line}")
            policy = match["policy"].replace("/", "_")
            key = (campaign, policy, int(match["seed"]), match["dx"], match["dy"])
            try:
                rate = float(match["success"])
            except ValueError as exc:
                raise DataError(f"{block_name(key)}: invalid success in {path}:{number}") from exc
            rows.setdefault(key, []).append({
                "success": rate, "exit": int(match["exit"]),
                "path": str(path), "line": number,
            })
    return rows


def inventory(root, wanted_by_campaign):
    """Discover even empty run directories, so partial arms cannot be omitted."""
    directories, rows, present = {}, {}, {}
    for campaign, wanted in sorted(wanted_by_campaign.items()):
        base = root / "outputs/eval" / campaign
        present[campaign] = base.exists() or (root / f"results_{campaign}").exists()
        rows.update(read_rows(root, campaign, wanted))
        for dirpath, _, _ in os.walk(base):
            path = Path(dirpath)
            match = DIR_RE.match(path.name)
            if match and match["policy"] in wanted:
                key = (campaign, match["policy"], int(match["seed"]), match["dx"], match["dy"])
                directories.setdefault(key, []).append(path)
    return directories, rows, present


def make_specs(args):
    specs, wanted = [], {}
    for task in args.tasks:
        pols = policies(task, args.training_seeds)
        for horizon in args.horizons:
            try:
                tags = {name: getattr(args, name).format(t=task, h=horizon) for name in (
                    "field_tag", "bench_tag", "legacy_field_tag", "legacy_bench_tag")}
            except (KeyError, IndexError, ValueError) as exc:
                raise DataError(f"campaign configuration block task={task} h={horizon}: invalid tag pattern: {exc}") from exc
            if tags["field_tag"] == tags["bench_tag"]:
                raise DataError(f"task={task} h={horizon}: field and bench campaigns must be distinct")
            for name, tag in tags.items():
                if name == "legacy_bench_tag" and horizon != 5:
                    continue  # The legacy bench top-up exists only at h=5.
                selected = ("base", "orig") if name.startswith("legacy") else ARMS
                wanted.setdefault(tag, set()).update(p for a in selected for p in pols[a].values())
            specs.append({"task": task, "horizon": horizon, "tags": tags, "policies": pols,
                          "training_seeds": tuple(args.training_seeds)})
    return specs, wanted


def select_blocks(spec, directories, rows, present, allowed):
    """Fix denominators before harvesting or calculating any estimate."""
    tags, pols = spec["tags"], spec["policies"]
    field, bench = tags["field_tag"], tags["bench_tag"]
    evidence = set(directories) | set(rows)
    active, notes, completeness, required = [], [], {}, set()
    bench_seeds = FIELD_SEEDS + TOPUP_SEEDS if present[bench] else FIELD_SEEDS
    warnings = []
    if tuple(spec["training_seeds"]) != TRAINING_SEEDS:
        warnings.append(f"WARNING: training seeds restricted to {list(spec['training_seeds'])}; "
                        "the intervals carry no training-seed uncertainty and the readout "
                        "must be labelled as seed-restricted.")
    if not present[bench]:
        warnings.append(f"WARNING: campaign={bench} absent; B uses bench_seeds={list(bench_seeds)} "
                        f"from campaign={field} only, with no historical substitution.")
    for arm in ARMS:
        observed = any(k[0] in (field, bench) and k[1] in pols[arm].values() for k in evidence)
        if not observed:
            if arm not in allowed:
                expected = ", ".join(pols[arm].values())
                raise MissingArmError(f"task={spec['task']} h={spec['horizon']} arm={arm}: "
                                      f"required arm missing in campaign={field}/{bench}; policies={expected}; "
                                      "first required seed=0 cell=(0,0)")
            completeness[arm] = {"status": "allowed_absent"}
            notes.append(f"Arm {arm} is allowed absent; all contrasts requiring {arm} are omitted.")
            continue
        active.append(arm)
        for policy in pols[arm].values():
            required.update((field, policy, s, *c) for s in FIELD_SEEDS for c in CELLS6)
            if present[bench]:
                required.update((bench, policy, s, *BENCH) for s in TOPUP_SEEDS)
        completeness[arm] = {
            "status": "complete", "policies": list(pols[arm].values()),
            "training_seeds": [] if arm == "base" else list(spec["training_seeds"]),
            "field_seeds": list(FIELD_SEEDS), "field_cells": list(CELLS6),
            "field_blocks": 18 * len(pols[arm]), "bench_seeds": list(bench_seeds),
            "bench_blocks": len(bench_seeds) * len(pols[arm]), "episodes_per_block": 20,
        }
    if not active:
        raise DataError(f"task={spec['task']} h={spec['horizon']} campaign={field}: all arms absent")
    # Historical rows are required only for the new base/orig policies being compared.
    for arm in ("base", "orig"):
        if arm not in active:
            continue
        for policy in pols[arm].values():
            required.update((tags["legacy_field_tag"], policy, s, *c)
                            for s in FIELD_SEEDS for c in CELLS6)
            if spec["horizon"] == 5 and present[bench]:
                required.update((tags["legacy_bench_tag"], policy, s, *BENCH) for s in TOPUP_SEEDS)
    spec.update(active=active, bench_seeds=bench_seeds, notes=notes, warnings=warnings,
                completeness=completeness)
    return required


def harvest_checked(required, directories, rows, csv_path):
    """Preflight required raw blocks, then use the canonical harvester and loader.

    harvest silently skips malformed JSON and overwrites duplicate source keys.
    Validate first, and harvest only selected run directories, so unrelated
    policies (including malformed or unfinished runs) are truly ignored.
    """
    harvested, checks = {}, []
    for key in sorted(required):
        label = block_name(key)
        paths = directories.get(key, [])
        if len(paths) != 1:
            raise DataError(f"{label}: expected one eval directory, found {len(paths)}: {paths}")
        path = paths[0] / "eval_info.json"
        try:
            info = json.loads(path.read_text())
            rewards = np.asarray(info["per_task"][0]["metrics"]["sum_rewards"], dtype=float)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise DataError(f"{label}: missing or malformed {path}: {exc}") from exc
        if rewards.shape != (20,) or not np.all(np.isfinite(rewards)):
            raise DataError(f"{label}: expected exactly 20 finite episode rewards, shape={rewards.shape}")
        # DIR_RE's string seed is retained in the canonical CSV.
        found = harvest(paths[0].parent, [paths[0].name], {paths[0].name: key[0]})
        raw_key = (key[0], key[1], str(key[2]), key[3], key[4])
        if set(found) != {raw_key} or len(found[raw_key]) != 20:
            raise DataError(f"{label}: canonical harvest did not produce exactly the expected block")
        mean = float(np.mean([value for _, value in found[raw_key]]))
        receipts = rows.get(key, [])
        if not receipts:
            raise DataError(f"{label}: missing row in results_{key[0]}/rows_*.txt")
        for receipt in receipts:
            if not np.isfinite(receipt["success"]) or abs(receipt["success"] - mean) > 1e-6:
                raise DataError(f"{label}: row success={receipt['success']} != episode mean={mean}; "
                                f"{receipt['path']}:{receipt['line']}")
        checks.append({"campaign": key[0], "policy": key[1], "seed": key[2],
                       "cell": list(key[3:]), "episode_mean": mean, "rows": receipts})
        harvested.update(found)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_FIELDS)
        for key, outcomes in sorted(harvested.items()):
            writer.writerows([*key, episode, success] for episode, success in outcomes)
    return load_blocks(csv_path), checks


def checked_block(data, campaign, policy, seeds, cells):
    source = data.get((campaign, policy), {})
    result = {}
    for seed in seeds:
        result[seed] = {}
        for cell in cells:
            key = (campaign, policy, seed, *cell)
            eps = source.get(seed, {}).get(cell)
            if eps is None or len(eps) != 20 or not np.all((eps == 0) | (eps == 1)):
                raise DataError(f"{block_name(key)}: loaded block must contain exactly 20 binary outcomes")
            result[seed][cell] = eps
    return result


def merged_bench_block(data, field, bench, policy, bench_seeds):
    result = checked_block(data, field, policy, FIELD_SEEDS, (BENCH,))
    if len(bench_seeds) == 10:
        result.update(checked_block(data, bench, policy, TOPUP_SEEDS, (BENCH,)))
    return result


def task_blocks(data, spec):
    field, bench = spec["tags"]["field_tag"], spec["tags"]["bench_tag"]
    return {arm: {ts: {
        "field": checked_block(data, field, policy, FIELD_SEEDS, CELLS6),
        "bench": merged_bench_block(data, field, bench, policy, spec["bench_seeds"]),
    } for ts, policy in spec["policies"][arm].items()} for arm in spec["active"]}


def task_point_estimates(blocks, spec, ref_cells):
    arms = {}
    for arm, by_ts in blocks.items():
        individual = {}
        for ts, block in by_ts.items():
            individual[str(ts) if arm != "base" else "base"] = {
                "policy": spec["policies"][arm][ts],
                "F_ref": stat_mean(block["field"], ref_cells),
                "F_all6": stat_mean(block["field"], CELLS6),
                "B": stat_mean(block["bench"], (BENCH,)),
            }
        arms[arm] = {
            "point": {metric: float(np.mean([v[metric] for v in individual.values()]))
                      for metric in ("F_ref", "F_all6", "B")},
            "per_training_seed": individual,
            "per_cell": [{"cell": list(cell), "mean": float(np.mean([
                stat_mean(b["field"], (cell,)) for b in by_ts.values()]))} for cell in CELLS6],
            "per_cell_source": "field campaign, eval seeds 0,1,2 (including the bench cell)",
            "bench_seeds": list(spec["bench_seeds"]),
        }
    return arms


def contrast_values(values):
    out = {}
    for metric, prefix in (("F_ref", "F"), ("B", "B")):
        for left, right in (("bs", "base"), ("bs", "orig"), ("orig", "base")):
            if left in values and right in values:
                out[f"{prefix}_{left}_minus_{right}"] = values[left][metric] - values[right][metric]
    for arm in ("orig", "bs"):
        if arm in values and "base" in values:
            out[f"dF_{arm}"] = values["base"]["F_ref"] - values[arm]["F_ref"]
    if "dF_orig" in out and "dF_bs" in out:
        out[BIN_HALF] = out["dF_bs"] - 0.5 * out["dF_orig"]
        out[BIN_QUARTER] = out["dF_bs"] - 0.25 * out["dF_orig"]
    return out


def evaluation_plan_scope(task, horizon, endpoint):
    return f"basestats/task{task}/h{horizon}/{endpoint}"


def task_replicates(blocks, spec, ref_cells, rng, n_replicates, points):
    draws = {key: [] for key in points}
    valid = 0
    seeds = tuple(spec["training_seeds"])
    for _ in range(n_replicates):
        planner = SharedOutcomeResamplingPlan(rng)
        # Matched training-seed pairs: the same resampled seed list serves orig and bs.
        # For the default seeds (1, 2, 3) this consumes the generator exactly as
        # rng.integers(1, 4, 3) would, so the default stream is unchanged.
        ts_draw = tuple(seeds[int(i)] for i in rng.integers(0, len(seeds), len(seeds)))
        field_plan = draw_evaluation_plan(
            None, 3, 20, CELLS6, planner,
            evaluation_plan_scope(spec["task"], spec["horizon"], "field"))
        bench_plan = draw_evaluation_plan(
            None, len(spec["bench_seeds"]), 20, (BENCH,), planner,
            evaluation_plan_scope(spec["task"], spec["horizon"], "bench"))
        values, missing = {}, False
        for arm, by_ts in blocks.items():
            # Cache each selected training policy once. Repeated ts slots still
            # contribute repeatedly to the mean; orig and bs share ts_draw.
            choice = (0,) if arm == "base" else ts_draw
            cache = {}
            for ts in set(choice):
                block = by_ts.get(ts, {})
                cache[ts] = {
                    "F_ref": stat_mean(block.get("field", {}), ref_cells, field_plan),
                    "B": stat_mean(block.get("bench", {}), (BENCH,), bench_plan),
                }
            if any(v is None for stats in cache.values() for v in stats.values()):
                missing = True
                break
            values[arm] = {metric: float(np.mean([cache[s][metric] for s in choice]))
                           for metric in ("F_ref", "B")}
        if missing:
            continue
        contrasts = contrast_values(values)
        if any(not np.isfinite(v) for v in contrasts.values()):
            continue
        valid += 1
        for key in points:
            draws[key].append(contrasts[key])
    if not valid:
        raise DataError(f"task={spec['task']} h={spec['horizon']} campaigns={spec['tags']}: "
                        "no valid bootstrap replicates")
    return {key: {"point": point, "ci": percentile_interval(draws[key]),
                  "p": boot_p(np.asarray(draws[key]), point)} for key, point in points.items()}, valid


def classify(contrasts):
    if "dF_orig" not in contrasts:
        return {"label": "unavailable", "reason": "base or orig arm absent"}
    if contrasts["dF_orig"]["point"] < 0.15:
        return {"label": "absolute_only", "reason": "dF_orig < 0.15; no ratio interpretation"}
    if "dF_bs" not in contrasts:
        return {"label": "unavailable", "reason": "bs arm absent"}
    boundaries = {key: {"ci": contrasts[key]["ci"], "resolved": bool(
        contrasts[key]["ci"][0] > 0 or contrasts[key]["ci"][1] < 0)}
        for key in (BIN_HALF, BIN_QUARTER)}
    if contrasts[BIN_HALF]["point"] >= 0:
        label, relevant = "persists", (BIN_HALF,)
    elif contrasts[BIN_QUARTER]["point"] <= 0:
        label, relevant = "disappears", (BIN_QUARTER,)
    else:
        label, relevant = "between", (BIN_HALF, BIN_QUARTER)
    resolved = all(boundaries[key]["resolved"] for key in relevant)
    return {"label": label if resolved else label + "_unresolved", "point_bin": label,
            "resolved": resolved, "boundaries": boundaries,
            "interpretation": "the translated loss " + (
                "persists" if label == "persists" else "is attenuated")
                + " under base-statistics fine-tuning"}


def replication_part(data, spec, endpoint, new_tag, legacy_tag, seeds, cells):
    identical, total, differing, count, maximum = 0, 0, [], 0, 0.0
    for arm in ("base", "orig"):
        if arm not in spec["active"]:
            continue
        for policy in spec["policies"][arm].values():
            new = checked_block(data, new_tag, policy, seeds, cells)
            legacy = checked_block(data, legacy_tag, policy, seeds, cells)
            for seed in seeds:
                for cell in cells:
                    left, right = new[seed][cell], legacy[seed][cell]
                    same = int(np.count_nonzero(left == right))
                    identical += same
                    total += 20
                    count += 1
                    maximum = max(maximum, abs(float(left.mean() - right.mean())))
                    if same != 20:
                        differing.append({
                            "policy": policy, "seed": seed, "cell": list(cell),
                            "new_success": float(left.mean()), "legacy_success": float(right.mean()),
                            "new_episodes": left.tolist(), "legacy_episodes": right.tolist(),
                            "differing_episode_ids": np.flatnonzero(left != right).tolist(),
                        })
    return {"endpoint": endpoint, "new_tag": new_tag, "legacy_tag": legacy_tag,
            "status": ("not_applicable" if not total else "trivial_pass_same_tag" if new_tag == legacy_tag
                       else "pass" if not differing else "differences_reported"),
            "note": "Same campaign tag; replication check trivially passes." if new_tag == legacy_tag
                    else "Report only; historical outcomes never replace new outcomes.",
            "compared_cell_seed_rows": count, "compared_episodes": total,
            "identical_episodes": identical, "fraction_identical_episodes": identical / total if total else None,
            "differing_cell_seed_rows": len(differing), "max_abs_success_rate_difference": maximum,
            "differing": differing}


def replication_check(data, spec):
    tags = spec["tags"]
    parts = {"field": replication_part(data, spec, "field", tags["field_tag"],
                                      tags["legacy_field_tag"], FIELD_SEEDS, CELLS6)}
    if spec["horizon"] == 5 and len(spec["bench_seeds"]) == 10:
        parts["bench"] = replication_part(data, spec, "bench", tags["bench_tag"],
                                         tags["legacy_bench_tag"], TOPUP_SEEDS, (BENCH,))
    else:
        parts["bench"] = {"status": "not_applicable", "note": (
            "Legacy bench top-up exists only at h=5; no horizons are mixed."
            if spec["horizon"] != 5 else "New bench top-up absent; no top-up rows to compare.")}
    compared = [part for part in parts.values() if part.get("compared_episodes", 0)]
    total = sum(part["compared_episodes"] for part in compared)
    identical = sum(part["identical_episodes"] for part in compared)
    return {"parts": parts, "compared_episodes": total,
            "fraction_identical_episodes": identical / total if total else None,
            "differing_cell_seed_rows": sum(p["differing_cell_seed_rows"] for p in compared),
            "max_abs_success_rate_difference": max(
                (p["max_abs_success_rate_difference"] for p in compared), default=0.0)}


def interval_text(contrast):
    lo, hi = contrast["ci"]
    return f"{contrast['point']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def analyze_task(data, spec, cells, rng, replicates):
    blocks = task_blocks(data, spec)
    arms = task_point_estimates(blocks, spec, cells)
    points = contrast_values({arm: entry["point"] for arm, entry in arms.items()})
    contrasts, valid = task_replicates(blocks, spec, cells, rng, replicates, points)
    warnings = list(spec["warnings"])
    for name in ("B_bs_minus_base", "B_bs_minus_orig"):
        if name in contrasts and contrasts[name]["point"] < -0.10:
            warnings.append(f"WARNING: standard success {name}={interval_text(contrasts[name])} "
                            "(95% CI); point estimate is below -0.10.")
    replication = replication_check(data, spec)
    if replication["differing_cell_seed_rows"]:
        warnings.append("WARNING: new and legacy episodes differ; investigate replication details. "
                        "Only new outcomes enter the estimates.")
    result = {"task": spec["task"], "horizon": spec["horizon"], "tags": spec["tags"],
              "ref_cells": list(cells), "bench_seeds": list(spec["bench_seeds"]), "arms": arms,
              "contrasts": contrasts, "classification": classify(contrasts),
              "warnings": warnings, "notes": spec["notes"], "replication": replication,
              "valid_replicates": valid, "dropped_replicates": replicates - valid,
              "block_completeness": spec["completeness"]}
    print(f"task={spec['task']} h={spec['horizon']} arms={','.join(arms)} "
          f"bench_seeds={len(spec['bench_seeds'])} valid={valid}/{replicates} "
          f"class={result['classification']['label']} replication_diffs={replication['differing_cell_seed_rows']}",
          flush=True)
    return result


def majority_statement(results, horizon):
    labels = {r["task"]: r["classification"]["label"] for r in results if r["horizon"] == horizon}
    for label in ("persists", "disappears", "between"):
        supporters = [t for t in (0, 5, 8) if labels.get(t) == label]
        if len(supporters) >= 2:
            wording = "the translated loss " + ("persists" if label == "persists" else "is attenuated")
            return {"status": "statement", "bin": label, "supporting_tasks": supporters,
                    "other_tasks": {str(t): labels.get(t, "not_evaluated")
                                    for t in (0, 5, 8) if t not in supporters},
                    "statement": wording + " under base-statistics fine-tuning",
                    "scope": "tasks {0, 5, 8} only; at least two resolved tasks in the same bin"}
    return {"status": "mixed_or_inconclusive", "statement": "mixed_or_inconclusive",
            "task_labels": {str(t): labels.get(t, "not_evaluated") for t in (0, 5, 8)},
            "scope": "tasks {0, 5, 8} only; fewer than two resolved tasks in the same bin"}


def markdown(report):
    lines = ["# Base-statistics fine-tuning control", "",
             "F_ref uses the fixed reference masks. F_all6 is secondary and includes the bench cell.",
             "Contrast intervals are 95% percentile intervals; p is the two-sided bootstrap sign-inversion p.",
             "Bootstrap pairs orig/bs training seeds and shares evaluation draws across all policies.", ""]
    for horizon, statement in report["statements"].items():
        lines += [f"## Horizon {horizon}", "",
                  "| Task | B base | F_ref base | B orig | F_ref orig | B bs | F_ref bs | B contrasts [95% CI] | F_ref contrasts [95% CI] |",
                  "|---|---:|---:|---:|---:|---:|---:|---|---|"]
        selected = [r for r in report["results"] if str(r["horizon"]) == horizon]
        for result in selected:
            values = [str(result["task"])]
            for arm in ARMS:
                point = result["arms"].get(arm, {}).get("point", {})
                values.extend(f"{point[m]:.4f}" if m in point else "absent" for m in ("B", "F_ref"))
            for prefix in ("B", "F"):
                values.append("<br>".join(f"{name}: {interval_text(value)}"
                              for name, value in result["contrasts"].items() if name.startswith(prefix + "_"))
                              or "omitted")
            lines.append("| " + " | ".join(values) + " |")
        lines += ["", f"Statement: **{statement['statement']}**. {statement['scope']}."]
        if "supporting_tasks" in statement:
            lines.append(f"Resolved bin: {statement['bin']}; supporting tasks: {statement['supporting_tasks']}; "
                         f"other tasks: {statement['other_tasks']}.")
        for result in selected:
            classification = result["classification"]
            lines += ["", f"### Task {result['task']}", "",
                      f"Classification: **{classification['label']}**. "
                      + classification.get("reason", classification.get("interpretation", "")) + ".",
                      f"Bench seeds: {result['bench_seeds']}; valid replicates: {result['valid_replicates']}; "
                      f"dropped: {result['dropped_replicates']}.", ""]
            for name, value in result["contrasts"].items():
                lines.append(f"- {name}: {interval_text(value)}; p={value['p']:.6g}.")
            lines += ["", *(result["notes"] or []), *(result["warnings"] or ["Warnings: none."]), ""]
            for endpoint, part in result["replication"]["parts"].items():
                text = f"Replication {endpoint}: {part['status']}. {part['note']}"
                if part.get("compared_episodes", 0):
                    text += (f" Identical episodes: {part['fraction_identical_episodes']:.6f}; "
                             f"differing cell-seed rows: {part['differing_cell_seed_rows']}/"
                             f"{part['compared_cell_seed_rows']}; maximum rate difference: "
                             f"{part['max_abs_success_rate_difference']:.6f}.")
                lines.append(text)
    meta = report["metadata"]
    lines += ["", "## Provenance", "", f"Script SHA256: `{meta['script_sha256']}`.",
              f"Masks SHA256: `{meta['masks_sha256']}`.",
              f"Harvested CSV: `{meta['episodes_csv']}`; SHA256: `{meta['episodes_csv_sha256']}`.",
              f"Requested replicates: {meta['replicates']}; seed: {meta['seed']}.",
              "Row-file exit codes and differing replication vectors are recorded in the JSON.", "",
              *[f"- {note}" for note in meta["module_assumptions"]]]
    return "\n".join(lines) + "\n"


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--tasks", type=int, nargs="+", choices=(0, 5, 8), default=[0, 5, 8])
    parser.add_argument("--horizons", type=int, nargs="+", choices=(5, 10), default=[5, 10])
    parser.add_argument("--field-tag", default="bs_t{t}_h{h}")
    parser.add_argument("--bench-tag", default="bsbench_t{t}_h{h}")
    parser.add_argument("--legacy-field-tag", default="r3rep_t{t}_h{h}")
    parser.add_argument("--legacy-bench-tag", default="o1bench_t{t}_h5")
    parser.add_argument("--allow-missing-arms", nargs="*", choices=ARMS, default=[])
    parser.add_argument("--training-seeds", type=int, nargs="+", choices=TRAINING_SEEDS,
                        default=list(TRAINING_SEEDS),
                        help="training seeds of the orig and bs arms to analyse (a subset gives a "
                             "seed-restricted readout)")
    parser.add_argument("--replicates", type=int, default=20000)
    parser.add_argument("--quick", action="store_true", help="use 2000 replicates")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--episodes-csv", type=Path, help="default: <out-json stem>_episodes.csv beside JSON")
    args = parser.parse_args(argv)
    args.replicates = 2000 if args.quick else args.replicates
    args.episodes_csv = args.episodes_csv or args.out_json.with_name(args.out_json.stem + "_episodes.csv")
    if args.replicates < 1 or args.seed < 0:
        raise DataError("bootstrap configuration block: replicates must be positive and seed nonnegative")
    if len(set(args.tasks)) != len(args.tasks) or len(set(args.horizons)) != len(args.horizons):
        raise DataError("analysis configuration block: duplicate tasks or horizons")
    if len(set(args.training_seeds)) != len(args.training_seeds):
        raise DataError("analysis configuration block: duplicate training seeds")
    args.training_seeds = sorted(args.training_seeds)
    outputs = [p.resolve() for p in (args.out_json, args.out_md, args.episodes_csv)]
    if len(set(outputs)) != 3:
        raise DataError("output configuration block: JSON, Markdown and episode CSV paths must be distinct")
    protected = [Path(__file__).resolve(), (args.root / "results/REFERENCE_MASKS.v1.json").resolve()]
    if any(p in protected for p in outputs):
        raise DataError("output configuration block: an output would overwrite a source file")
    return args


def main(argv=None) -> int:
    try:
        args = parse_args(argv)
        specs, wanted = make_specs(args)
        masks, mask_meta = read_masks(args.root, args.tasks)
        directories, rows, present = inventory(args.root, wanted)
        required = set()
        for spec in specs:
            required.update(select_blocks(spec, directories, rows, present, args.allow_missing_arms))
        data, row_checks = harvest_checked(required, directories, rows, args.episodes_csv)
        rng = np.random.default_rng(args.seed)
        results = [analyze_task(data, spec, masks[spec["task"]], rng, args.replicates) for spec in specs]
        assumptions = [
            "load_blocks enforces contiguous, unique episode IDs; cells remain STRING tuples.",
            "stat_mean is cell-balanced; strict 20-episode block checks precede its modulo indexing.",
            "One shared field scope and one separate bench scope are used per task/horizon replicate; "
            "each plan shares state indices and evaluation-seed slots across all compared policies.",
            "Episode i is official initial state i across policies, cells and evaluation seeds, "
            "using the supplied identity rule (results/state_maps/); maps are not revalidated here.",
            "harvest converts finite sum_rewards > 0 to success; required raw blocks are checked before harvesting.",
            "An allowed absent arm must be wholly absent; partial arms fail. A bench campaign is absent "
            "only when both its eval and results directories are absent.",
            "A persists/disappears bin requires its defining boundary resolved; between requires both. "
            "Intervals touching zero are unresolved.",
            "Per-cell means use field seeds 0-2; B uses the explicitly reported merged bench seeds.",
        ]
        metadata = {
            "script_sha256": sha256(__file__), "masks_sha256": mask_meta["sha256"], "masks": mask_meta,
            "root": str(args.root.resolve()), "tasks": args.tasks, "horizons": args.horizons,
            "tags": {name: getattr(args, name) for name in (
                "field_tag", "bench_tag", "legacy_field_tag", "legacy_bench_tag")},
            "replicates": args.replicates, "quick": args.quick, "seed": args.seed,
            "allow_missing_arms": args.allow_missing_arms, "training_seeds": args.training_seeds,
            "valid_replicates": {f"t{r['task']}_h{r['horizon']}": r["valid_replicates"] for r in results},
            "block_completeness": {f"t{r['task']}_h{r['horizon']}": r["block_completeness"] for r in results},
            "episodes_csv": str(args.episodes_csv.resolve()), "episodes_csv_sha256": sha256(args.episodes_csv),
            "harvested_blocks": len(required), "module_assumptions": assumptions,
        }
        report = {"metadata": metadata, "results": results, "row_cross_checks": row_checks,
                  "statements": {str(h): majority_statement(results, h) for h in args.horizons}}
        for path in (args.out_json, args.out_md):
            path.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        args.out_md.write_text(markdown(report))
        for result in results:
            for warning in result["warnings"]:
                print(f"task={result['task']} h={result['horizon']} {warning}")
        print("Files:\n" + "\n".join(str(p.resolve()) for p in (args.out_json, args.out_md, args.episodes_csv)))
        print("Module assumptions:\n" + "\n".join(assumptions))
        return 0
    except MissingArmError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (DataError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
