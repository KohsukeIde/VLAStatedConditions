#!/usr/bin/env python3
"""Recompute the inversion tables under the registered initial-state sampling unit.

Every LIBERO-Object task is evaluated on the same 20 initial states in every
evaluation seed and every offset cell.  The shipped inversion tables
(`make_multitask_sensitivity.py`, `make_inversion_familywise.py`) resample
certified cells (field side) or evaluation-seed labels (benchmark side) on
seed x cell matrices of block means, so the three seeds' repeated measurements
of one initial state enter as if they were independent replicates.

This module reloads the per-episode outcomes behind the 900 canonical rows,
checks that their block means reproduce the canonical matrices exactly, and
resamples initial states as clusters: one draw of state ids per task per
replicate, shared by every cell, evaluation-seed slot, and policy, with the
evaluation-seed slots drawn with replacement and crossed with the state draw
(Owen 2007, arXiv:0712.1111; Owen and Eckles 2012, arXiv:1106.2125).  Cells are
design factors and are never resampled; the tau=0.75 reference masks stay fixed
at their realized values.  Point estimates are unchanged by construction.

The tau-sensitivity table carries no interval, so it is re-emitted unchanged
with a note; the field-contrast intervals and the 60-contrast family-wise
analysis are recomputed with the same max-T / Holm machinery as the shipped
generator, only the bootstrap plan differs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from certification_data import (
    CANONICAL_CELLS,
    EPISODES_PER_CELL,
    POLICY_NAMES,
    POLICY_ORDER,
    SEEDS,
    CertificationDataError,
    default_input_paths,
    round_float,
    sha256_file,
)
from make_inversion_familywise import (
    ALPHA,
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_BOOTSTRAP_SEED,
    RANKED_POLICIES,
    _candidate_rows,
    _cells_from_tau_record,
    _format_interval,
    _holm_p_cell,
    _metric_cell,
    _rowwise_contrasts,
    attach_side_inference,
    family_summary,
    headline_verdicts_for,
    simultaneous_side_inference,
)
from make_multitask_certification_table import (
    MULTITASK_IDS,
    POLICY_ALIASES,
    TASK_IDS,
    default_multitask_paths,
)
from make_multitask_sensitivity import (
    CANONICAL_TAU,
    INVERSION_CANDIDATES,
    PRIMARY_WITNESS,
    QUOTED_CONTRASTS,
    _ci_payload,
    _load_sources,
    _tau_key,
    build_tau_sensitivity,
    inversion_verdict,
    paired_bench_contrast,
    paired_field_contrast,
    tau_markdown,
)


RESULTS_DIR = Path("results")
OUTPUT_DATE = "2026-09-06"
DEFAULT_EPISODES_FILENAME = f"certification_episodes_{OUTPUT_DATE}.csv"
OUTPUT_STEMS = ("inversion_multiplicity", "field_contrast_intervals", "tau_sensitivity")
OUTPUT_NAMES = tuple(
    f"{stem}_{OUTPUT_DATE}.{extension}"
    for stem in OUTPUT_STEMS
    for extension in ("json", "md")
) + (f"field_contrast_intervals_{OUTPUT_DATE}.tex", f"inversion_summary_{OUTPUT_DATE}.tex")
# Text-mode policy forms of the main-text `tab:inversions` fragment (the
# shipped `make_multitask_sensitivity.inversion_summary_latex` layout).
LATEX_POLICY_TEXT = {
    "pi0": r"$\pi_0$",
    "pi0.5": r"$\pi_{0.5}$",
    "SmolVLA": "SmolVLA",
    "SmolVLA+": r"SmolVLA$^{+}$",
    "VLA-JEPA": "VLA-JEPA",
}
# The manuscript's appendix table `tab:field-intervals` is \input from the
# generated .tex fragment, so the pre-fix hand-typed intervals cannot come
# back through a bare rebuild.
LATEX_POLICY = {
    "pi0.5": r"\pi_{0.5}",
    "pi0": r"\pi_0",
    "SmolVLA": r"\text{SmolVLA}",
    "SmolVLA+": r"\text{SmolVLA}^{+}",
    "VLA-JEPA": r"\text{VLA-JEPA}",
}
LATEX_METRIC = {"certified_field": "reference-reached success", "bench": "benchmark point"}
SHIPPED_FAMILYWISE = "inversion_multiplicity.json"
SHIPPED_CONTRASTS = "field_contrast_intervals.json"
SAMPLING_UNIT = "initial_state"
SAMPLING_DESCRIPTION = (
    "one draw of the task's initial-state ids per replicate, with replacement, "
    "shared by every cell, evaluation-seed slot, and policy; evaluation-seed "
    "slots drawn with replacement and crossed with the state draw; cells and "
    "reference masks fixed"
)
REFERENCES = (
    "Owen (2007), The pigeonhole bootstrap, arXiv:0712.1111",
    "Owen and Eckles (2012), Bootstrapping data arrays of arbitrary order, "
    "arXiv:1106.2125",
)
MIN_REPLICATES = 1_000
CHUNK_REPLICATES = 2_000
REQUIRED_COLUMNS = ("task", "policy", "seed", "dx", "dy", "episode", "success", "block_len")


class StateClusterError(CertificationDataError):
    """Raised when the per-episode rows do not reproduce the canonical data."""


def _policy_display_name(task: int, token: str) -> str:
    mapping = POLICY_NAMES if task == 0 else POLICY_ALIASES
    if token not in mapping:
        raise StateClusterError(f"task {task}: unknown policy token {token!r}")
    return mapping[token]


def _normalized_cell(dx: str, dy: str) -> tuple[float, float]:
    cell = (round(float(dx), 10), round(float(dy), 10))
    if cell not in CANONICAL_CELLS:
        raise StateClusterError(f"non-canonical cell {cell}")
    return cell


def load_episode_tensors(csv_path: Path, source: Mapping) -> dict:
    """Load per-episode outcomes as (seed, cell, state) tensors per task and policy.

    Every block must hold exactly EPISODES_PER_CELL episodes indexed 0..N-1 and
    its mean must reproduce the canonical seed x cell matrix entry exactly; the
    state index is the position of the initial state in the task's fixed pool,
    which is the same in every seed and every cell.
    """

    csv_path = Path(csv_path)
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in REQUIRED_COLUMNS if name not in (reader.fieldnames or [])]
        if missing:
            raise StateClusterError(f"episode file lacks columns {missing}")
        rows = list(reader)
    shape = (len(SEEDS), len(CANONICAL_CELLS), EPISODES_PER_CELL)
    tensors: dict[str, dict[str, np.ndarray]] = {
        str(task): {policy: np.full(shape, np.nan) for policy in POLICY_ORDER}
        for task in TASK_IDS
    }
    for row in rows:
        task = int(row["task"])
        if task not in TASK_IDS:
            raise StateClusterError(f"unexpected task {task}")
        policy = _policy_display_name(task, row["policy"])
        seed = int(row["seed"])
        if seed not in SEEDS:
            raise StateClusterError(f"unexpected seed {seed}")
        cell_index = CANONICAL_CELLS.index(_normalized_cell(row["dx"], row["dy"]))
        if int(row["block_len"]) != EPISODES_PER_CELL:
            raise StateClusterError(
                f"task {task} {policy} seed {seed}: block_len {row['block_len']} != {EPISODES_PER_CELL}"
            )
        episode = int(row["episode"])
        if not 0 <= episode < EPISODES_PER_CELL:
            raise StateClusterError(f"episode index {episode} outside the state pool")
        success = float(row["success"])
        if success not in (0.0, 1.0):
            raise StateClusterError(f"non-binary success {row['success']!r}")
        target = tensors[str(task)][policy]
        if not np.isnan(target[SEEDS.index(seed), cell_index, episode]):
            raise StateClusterError(
                f"duplicate episode: task {task} {policy} seed {seed} cell {cell_index} episode {episode}"
            )
        target[SEEDS.index(seed), cell_index, episode] = success
    for task_id, by_policy in tensors.items():
        for policy, tensor in by_policy.items():
            if np.isnan(tensor).any():
                missing_count = int(np.isnan(tensor).sum())
                raise StateClusterError(
                    f"task {task_id} {policy}: {missing_count} episodes missing"
                )
            canonical = np.asarray(source["matrices"][task_id][policy], dtype=float)
            block_means = tensor.mean(axis=2)
            if not np.allclose(block_means, canonical, atol=1e-12, rtol=0.0):
                worst = float(np.max(np.abs(block_means - canonical)))
                raise StateClusterError(
                    f"task {task_id} {policy}: episode block means disagree with the "
                    f"canonical matrix (max |diff| {worst:.6g})"
                )
    return {
        "tensors": tensors,
        "episodes_path": csv_path.name,
        "episodes_sha256": sha256_file(csv_path),
        "episode_rows": len(rows),
        "states_per_task": EPISODES_PER_CELL,
    }


def state_cluster_plan(
    rng: np.random.Generator,
    replicates: int,
    n_states: int = EPISODES_PER_CELL,
    n_seeds: int = len(SEEDS),
) -> dict:
    """Draw one shared state-id vector and one crossed seed-slot vector per replicate."""

    if replicates < 1:
        raise StateClusterError("at least one replicate is required")
    return {
        "state_idx": rng.integers(0, n_states, size=(replicates, n_states)),
        "seed_idx": rng.integers(0, n_seeds, size=(replicates, n_seeds)),
    }


def resample_policy_means(
    tensor: np.ndarray, plan: Mapping, chunk: int = CHUNK_REPLICATES
) -> np.ndarray:
    """Return (replicate, policy, seed slot, cell) means under one shared plan.

    `tensor` has shape (policy, seed, cell, state).  Each replicate applies the
    same state draw to every policy, seed slot, and cell, and the same seed-slot
    draw to every policy and cell.
    """

    tensor = np.asarray(tensor, dtype=float)
    if tensor.ndim != 4:
        raise StateClusterError("policy tensor must have shape (policy, seed, cell, state)")
    state_idx = np.asarray(plan["state_idx"])
    seed_idx = np.asarray(plan["seed_idx"])
    replicates = state_idx.shape[0]
    if seed_idx.shape[0] != replicates:
        raise StateClusterError("state and seed-slot draws must have the same replicate count")
    policies, _, cells, _ = tensor.shape
    out = np.empty((replicates, policies, seed_idx.shape[1], cells), dtype=float)
    for start in range(0, replicates, chunk):
        stop = min(start + chunk, replicates)
        gathered = tensor[:, seed_idx[start:stop]]
        picked = np.take_along_axis(
            gathered, state_idx[start:stop][None, :, None, None, :], axis=4
        )
        out[start:stop] = picked.mean(axis=4).transpose(1, 0, 2, 3)
    return out


def task_bootstrap_statistics(
    tensors_by_policy: Mapping[str, np.ndarray],
    mask_cells: Sequence[tuple[float, float]],
    plan: Mapping,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-replicate benchmark and reference-reached means for every policy."""

    if not mask_cells:
        raise StateClusterError("the reference mask is empty")
    stack = np.stack([tensors_by_policy[policy] for policy in POLICY_ORDER], axis=0)
    means = resample_policy_means(stack, plan)
    mask_indices = [CANONICAL_CELLS.index(cell) for cell in mask_cells]
    bench = means[:, :, :, CANONICAL_CELLS.index((0.0, 0.0))].mean(axis=2)
    field = means[:, :, :, mask_indices].mean(axis=(2, 3))
    return bench, field


def bootstrap_all_tasks(
    tensors: Mapping[str, Mapping[str, np.ndarray]],
    tau_payload: Mapping,
    replicates: int,
    random_seed: int,
) -> dict:
    if replicates < MIN_REPLICATES:
        raise StateClusterError(f"at least {MIN_REPLICATES:,} bootstrap replicates are required")
    tau_tasks = tau_payload["records"][_tau_key(CANONICAL_TAU)]["tasks"]
    streams = np.random.SeedSequence(random_seed).spawn(len(TASK_IDS))
    per_task = {}
    for task in TASK_IDS:
        task_id = str(task)
        cells = _cells_from_tau_record(tau_tasks[task_id])
        if not cells:
            raise StateClusterError(f"task {task} has an empty canonical reference mask")
        plan = state_cluster_plan(np.random.default_rng(streams[task]), replicates)
        bench, field = task_bootstrap_statistics(tensors[task_id], cells, plan)
        per_task[task_id] = {"cells": cells, "bench": bench, "field": field}
    return per_task


def _contrast_samples(per_task: Mapping, task_id: str, policy_a: str, policy_b: str, side: str) -> np.ndarray:
    samples = per_task[task_id][side]
    return samples[:, POLICY_ORDER.index(policy_a)] - samples[:, POLICY_ORDER.index(policy_b)]


def _load_json(path: Path | None) -> dict | None:
    if path is None:
        return None
    return json.loads(Path(path).read_text())


def build_familywise_payload(
    source: Mapping,
    tensor_info: Mapping,
    tau_payload: Mapping,
    per_task: Mapping,
    replicates: int,
    random_seed: int,
    before: Mapping | None,
) -> dict:
    contrasts = _rowwise_contrasts(source, tau_payload)
    bench_samples = np.empty((replicates, len(contrasts)), dtype=float)
    field_samples = np.empty((replicates, len(contrasts)), dtype=float)
    for column, row in enumerate(contrasts):
        task_id = str(row["task"])
        bench_samples[:, column] = _contrast_samples(
            per_task, task_id, row["policy_a"], row["policy_b"], "bench"
        )
        field_samples[:, column] = _contrast_samples(
            per_task, task_id, row["policy_a"], row["policy_b"], "field"
        )
        for metric_name, samples in (
            ("bench", bench_samples[:, column]),
            ("reference_reached_field", field_samples[:, column]),
        ):
            metric = row[metric_name]
            interval, excludes_zero = _ci_payload(samples)
            metric["cell_seed_design_rowwise_ci_95"] = metric["rowwise_ci_95"]
            metric["cell_seed_design_rowwise_excludes_zero"] = metric["rowwise_excludes_zero"]
            metric["rowwise_ci_95"] = interval
            metric["rowwise_excludes_zero"] = excludes_zero
            metric["rowwise_ci_design"] = (
                "state-cluster bootstrap percentile interval (inverse ECDF at 0.025 and 0.975)"
            )
        row["cell_seed_design_nominal_inversion"] = row["nominal_inversion"]
        row["nominal_inversion"] = bool(
            row["point_sign_opposition"]
            and row["bench"]["rowwise_excludes_zero"] is True
            and row["reference_reached_field"]["rowwise_excludes_zero"] is True
        )
    estimates = np.asarray(
        [
            [
                float(row["bench"]["_point_estimate_unrounded"]),
                float(row["reference_reached_field"]["_point_estimate_unrounded"]),
            ]
            for row in contrasts
        ],
        dtype=float,
    )
    side_inference = {
        "bench": simultaneous_side_inference(estimates[:, 0], bench_samples, ALPHA),
        "reference_reached_field": simultaneous_side_inference(
            estimates[:, 1], field_samples, ALPHA
        ),
    }
    attach_side_inference(contrasts, side_inference)
    candidates = _candidate_rows(contrasts)
    summary = family_summary(contrasts, candidates)
    payload = {
        "schema": "libero_object_support-inversion-multiplicity-state-cluster-v1",
        "metadata": {
            **dict(source["metadata"]),
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "episodes_file": tensor_info["episodes_path"],
            "episodes_sha256": tensor_info["episodes_sha256"],
            "episode_rows": tensor_info["episode_rows"],
            "states_per_task": tensor_info["states_per_task"],
            "sampling_unit": SAMPLING_UNIT,
            "bootstrap_sampling_order": SAMPLING_DESCRIPTION,
            "bootstrap_replicates": replicates,
            "bootstrap_random_seed": random_seed,
            "ranked_policies": list(RANKED_POLICIES),
            "tasks": list(TASK_IDS),
            "pair_task_family_size": len(contrasts),
            "reference_variant": PRIMARY_WITNESS,
            "reference_threshold": CANONICAL_TAU,
            "reference_masks_fixed_before_bootstrap": True,
            "point_estimates": (
                "identical to the seed x cell design by construction; the loader "
                "verifies every episode block mean against the canonical matrices"
            ),
            "supersedes": SHIPPED_FAMILYWISE,
            "references": list(REFERENCES),
        },
        "inference": {
            "alpha": ALPHA,
            "nominal_rule": (
                "opposite nonzero point signs and both state-cluster rowwise 95% "
                "percentile intervals exclude zero"
            ),
            "simultaneous_ci": (
                f"separate two-sided max-|T| 95% intervals over all {len(contrasts)} benchmark "
                f"effects and all {len(contrasts)} reference-reached-field effects, studentized by "
                "the state-cluster bootstrap standard error"
            ),
            "field_resampling": SAMPLING_DESCRIPTION,
            "bench_resampling": (
                "same state and seed-slot draw as the field side, read at the single "
                "benchmark cell"
            ),
            "multiplicity": (
                f"Holm adjustment separately over all {len(contrasts)} two-sided benchmark p-values "
                f"and all {len(contrasts)} two-sided reference-reached-field p-values"
            ),
            "plus_one_resolution_floor": {
                "raw_p_value": 1.0 / (replicates + 1.0),
                "first_holm_adjusted_upper_bound": min(1.0, len(contrasts) / (replicates + 1.0)),
            },
            "familywise_rule": (
                "opposite point signs; both side-specific max-T intervals exclude zero; "
                "and both side-specific Holm-adjusted p-values are <= 0.05"
            ),
            "max_t_critical_values": {
                metric: round_float(inference["critical_value"])
                for metric, inference in side_inference.items()
            },
        },
        "summary": summary,
        "headline_verdicts": headline_verdicts_for(candidates),
        "candidates": candidates,
        "contrasts": contrasts,
    }
    if before is not None:
        payload["before_after"] = compare_familywise(before, payload)
    return payload


def compare_familywise(before: Mapping, after: Mapping) -> dict:
    """Side-by-side record of the shipped design and the state-cluster design."""

    before_rows = {row["id"]: row for row in before["contrasts"]}
    rows = []
    changed = []
    point_mismatches = []
    for row in after["contrasts"]:
        old = before_rows.get(row["id"])
        if old is None:
            raise StateClusterError(f"shipped analysis lacks contrast {row['id']}")
        record = {"id": row["id"], "task": row["task"], "direction": row["direction"]}
        for metric_name in ("bench", "reference_reached_field"):
            new_metric = row[metric_name]
            old_metric = old[metric_name]
            if new_metric["point_estimate"] != old_metric["point_estimate"]:
                point_mismatches.append(row["id"])
            record[metric_name] = {
                "point_estimate": new_metric["point_estimate"],
                "rowwise_ci_95_before": old_metric["rowwise_ci_95"],
                "rowwise_ci_95_after": new_metric["rowwise_ci_95"],
                "simultaneous_ci_95_before": old_metric["simultaneous_ci_95"],
                "simultaneous_ci_95_after": new_metric["simultaneous_ci_95"],
                "holm_adjusted_p_value_before": old_metric["holm_adjusted_p_value"],
                "holm_adjusted_p_value_after": new_metric["holm_adjusted_p_value"],
                "bootstrap_se_before": old_metric["hierarchical_cluster_bootstrap_se"],
                "bootstrap_se_after": new_metric["hierarchical_cluster_bootstrap_se"],
            }
        for key in ("nominal_inversion", "familywise_survives", "survivor_evidence_class"):
            record[f"{key}_before"] = old[key]
            record[f"{key}_after"] = row[key]
        record["class_changed"] = any(
            old[key] != row[key]
            for key in ("nominal_inversion", "familywise_survives", "survivor_evidence_class")
        )
        rows.append(record)
        if record["class_changed"]:
            changed.append(record)
    if point_mismatches:
        raise StateClusterError(
            f"point estimates differ from the shipped analysis: {point_mismatches}"
        )
    summary_keys = (
        "point_sign_oppositions",
        "nominal_inversions",
        "max_t_both_ci_separated",
        "bench_holm_significant",
        "field_holm_significant",
        "holm_both_sides_significant",
        "familywise_surviving_inversions",
        "evidence_backed_familywise_surviving_inversions",
        "convention_driven_zero_variance_familywise_surviving_inversions",
        "registered_candidate_nominal_inversions",
        "registered_candidate_familywise_survivors",
    )
    return {
        "before_design": before["metadata"].get("bootstrap_sampling_order"),
        "after_design": SAMPLING_DESCRIPTION,
        "point_estimates_identical": True,
        "summary": {
            key: {"before": before["summary"][key], "after": after["summary"][key]}
            for key in summary_keys
        },
        "max_t_critical_values": {
            "before": before["inference"]["max_t_critical_values"],
            "after": after["inference"]["max_t_critical_values"],
        },
        "class_changed_contrasts": changed,
        "contrasts": rows,
    }


def build_field_contrast_payload(
    source: Mapping,
    tensor_info: Mapping,
    tau_payload: Mapping,
    per_task: Mapping,
    replicates: int,
    random_seed: int,
    before: Mapping | None,
) -> dict:
    tau_record = tau_payload["records"][_tau_key(CANONICAL_TAU)]
    contrasts = []
    for contrast_id, task_id, policy_a, policy_b, role in QUOTED_CONTRASTS:
        primary = tau_record["tasks"][task_id]["variants"][PRIMARY_WITNESS]
        cells = tuple(
            (float(row["dx"]), float(row["dy"])) for row in primary["mask"]["certified_cells"]
        )
        if cells != tuple(per_task[task_id]["cells"]):
            raise StateClusterError(f"task {task_id}: bootstrap mask differs from the tau record")
        matrices = source["matrices"][task_id]
        field = paired_field_contrast(matrices[policy_a], matrices[policy_b], cells)
        bench = paired_bench_contrast(matrices[policy_a], matrices[policy_b])
        for metric, side in ((field, "field"), (bench, "bench")):
            metric["cell_seed_design_ci_95"] = metric["ci_95"]
            metric["cell_seed_design_excludes_zero"] = metric["excludes_zero"]
            metric["cell_seed_design_bootstrap_draws"] = metric["bootstrap_draws"]
            if not metric["defined"]:
                continue
            samples = _contrast_samples(per_task, task_id, policy_a, policy_b, side)
            interval, excludes_zero = _ci_payload(samples)
            metric["ci_95"] = interval
            metric["excludes_zero"] = excludes_zero
            metric["bootstrap_draws"] = int(replicates)
            metric["resampling_unit"] = "paired initial-state cluster, evaluation-seed slots crossed"
        field.update(
            {
                "variant": PRIMARY_WITNESS,
                "source_variant": primary["source_variant"],
                "tau": CANONICAL_TAU,
                "strata": "cells fixed; reference mask fixed at its realized tau=0.75 value",
            }
        )
        bench.update(
            {
                "strata": None,
                "note": "single benchmark cell; the same state and seed-slot draw as the field side",
            }
        )
        contrasts.append(
            {
                "id": contrast_id,
                "role": role,
                "task": int(task_id),
                "policy_a": policy_a,
                "policy_b": policy_b,
                "direction": f"{policy_a} - {policy_b}",
                "certified_field": field,
                "bench": bench,
            }
        )
    by_id = {row["id"]: row for row in contrasts}
    inversion_summary = []
    for contrast_id, task_id, policy_a, policy_b in INVERSION_CANDIDATES:
        contrast = by_id[contrast_id]
        classification = inversion_verdict(contrast["bench"], contrast["certified_field"])
        previous = inversion_verdict(
            {
                "point_estimate": contrast["bench"]["point_estimate"],
                "excludes_zero": contrast["bench"]["cell_seed_design_excludes_zero"],
            },
            {
                "point_estimate": contrast["certified_field"]["point_estimate"],
                "excludes_zero": contrast["certified_field"]["cell_seed_design_excludes_zero"],
            },
        )
        inversion_summary.append(
            {
                "id": contrast_id,
                "task": int(task_id),
                "policy_a": policy_a,
                "policy_b": policy_b,
                "direction": contrast["direction"],
                "bench": contrast["bench"],
                "certified_field": contrast["certified_field"],
                **classification,
                "cell_seed_design_significance": previous["significance"],
                "cell_seed_design_verdict": previous["verdict"],
            }
        )
    excludes = []
    does_not_exclude = []
    for contrast in contrasts:
        for metric_name in ("certified_field", "bench"):
            metric = contrast[metric_name]
            entry = {
                "contrast_id": contrast["id"],
                "task": contrast["task"],
                "direction": contrast["direction"],
                "metric": metric_name,
                "point_estimate": metric["point_estimate"],
                "ci_95": metric["ci_95"],
            }
            if metric["excludes_zero"] is True:
                excludes.append(entry)
            elif metric["excludes_zero"] is False:
                does_not_exclude.append(entry)
    payload = {
        "schema": "libero-multitask-field-contrast-intervals-state-cluster-v1",
        "metadata": {
            **dict(source["metadata"]),
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "episodes_file": tensor_info["episodes_path"],
            "episodes_sha256": tensor_info["episodes_sha256"],
            "states_per_task": tensor_info["states_per_task"],
            "sampling_unit": SAMPLING_UNIT,
            "supersedes": SHIPPED_CONTRASTS,
            "references": list(REFERENCES),
        },
        "bootstrap": {
            "confidence_level": 0.95,
            "randomness": f"{replicates:,} replicates, deterministic seed {random_seed}",
            "quantile": "inverse empirical CDF at 0.025 and 0.975",
            "certified_field": SAMPLING_DESCRIPTION,
            "bench": "same draw as the field side, read at the single benchmark cell",
            "replicates": replicates,
            "random_seed": random_seed,
        },
        "contrasts": contrasts,
        "inversion_summary": inversion_summary,
        "inversion_verdict_counts": {
            label: sum(row["significance"] == label for row in inversion_summary)
            for label in ("both-sides", "one-side", "directional", "none", "undefined")
        },
        "exclusion_summary": {
            "excludes_zero": excludes,
            "does_not_exclude_zero": does_not_exclude,
        },
    }
    if before is not None:
        payload["before_after"] = compare_field_contrasts(before, payload)
    return payload


def compare_field_contrasts(before: Mapping, after: Mapping) -> dict:
    before_rows = {row["id"]: row for row in before["contrasts"]}
    rows = []
    for row in after["contrasts"]:
        old = before_rows.get(row["id"])
        if old is None:
            raise StateClusterError(f"shipped contrast intervals lack {row['id']}")
        record = {"id": row["id"], "task": row["task"], "direction": row["direction"]}
        for metric_name in ("bench", "certified_field"):
            if old[metric_name]["point_estimate"] != row[metric_name]["point_estimate"]:
                raise StateClusterError(
                    f"{row['id']} {metric_name}: point estimate differs from the shipped table"
                )
            record[metric_name] = {
                "point_estimate": row[metric_name]["point_estimate"],
                "ci_95_before": old[metric_name]["ci_95"],
                "ci_95_after": row[metric_name]["ci_95"],
                "excludes_zero_before": old[metric_name]["excludes_zero"],
                "excludes_zero_after": row[metric_name]["excludes_zero"],
            }
        rows.append(record)
    before_summary = {row["id"]: row for row in before["inversion_summary"]}
    candidates = [
        {
            "id": row["id"],
            "task": row["task"],
            "direction": row["direction"],
            "significance_before": before_summary[row["id"]]["significance"],
            "significance_after": row["significance"],
            "verdict_before": before_summary[row["id"]]["verdict"],
            "verdict_after": row["verdict"],
        }
        for row in after["inversion_summary"]
    ]
    return {
        "point_estimates_identical": True,
        "inversion_verdict_counts": {
            "before": before["inversion_verdict_counts"],
            "after": after["inversion_verdict_counts"],
        },
        "candidates": candidates,
        "contrasts": rows,
    }


def build_payloads(
    source: Mapping,
    tensor_info: Mapping,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    random_seed: int = DEFAULT_BOOTSTRAP_SEED,
    before_familywise: Mapping | None = None,
    before_contrasts: Mapping | None = None,
) -> dict:
    tau_payload = build_tau_sensitivity(source)
    per_task = bootstrap_all_tasks(tensor_info["tensors"], tau_payload, replicates, random_seed)
    familywise = build_familywise_payload(
        source, tensor_info, tau_payload, per_task, replicates, random_seed, before_familywise
    )
    contrasts = build_field_contrast_payload(
        source, tensor_info, tau_payload, per_task, replicates, random_seed, before_contrasts
    )
    tau_payload = dict(tau_payload)
    tau_payload["metadata"] = {
        **tau_payload["metadata"],
        "sampling_unit_note": (
            "this table reports point estimates only (rounded means and their "
            "sign relations); it carries no interval, so the initial-state "
            "sampling unit leaves it unchanged; re-emitted for dated traceability"
        ),
        "episodes_sha256": tensor_info["episodes_sha256"],
    }
    return {"familywise": familywise, "field_contrasts": contrasts, "tau": tau_payload}


def _yes(value: bool) -> str:
    return "YES" if value else "NO"


def familywise_markdown(payload: Mapping) -> str:
    metadata = payload["metadata"]
    summary = payload["summary"]
    inference = payload["inference"]
    lines = [
        "# Inversion multiplicity analysis under the initial-state sampling unit",
        "",
        (
            f"Same {summary['total_contrasts']} contrasts, same fixed `tau=0.75` VLA-JEPA reference masks, same "
            "max-|T| and Holm machinery as `inversion_multiplicity.md`; only the "
            "bootstrap unit differs. Each replicate draws the task's 20 initial-state "
            "ids once (with replacement) and applies that draw to every cell, "
            "evaluation-seed slot, and policy; evaluation-seed slots are drawn with "
            "replacement and crossed with the state draw; cells are fixed design "
            "factors. Point estimates are identical to the shipped table by "
            f"construction (verified at load time against the canonical {metadata['accepted_rows']['total']} rows)."
        ),
        "",
        f"Episodes: `{metadata['episodes_file']}` (sha256 `{metadata['episodes_sha256']}`), "
        f"{metadata['episode_rows']:,} rows, {metadata['states_per_task']} states per task. "
        f"Bootstrap: {metadata['bootstrap_replicates']:,} replicates, seed "
        f"`{metadata['bootstrap_random_seed']}`; max-|T| critical values "
        f"`{inference['max_t_critical_values']['bench']:.6f}` (bench) and "
        f"`{inference['max_t_critical_values']['reference_reached_field']:.6f}` (field).",
        "",
        "## Summary",
        "",
        "| quantity | count |",
        "|---|---:|",
        f"| tested pair-task contrasts | {summary['total_contrasts']} |",
        f"| opposite point signs | {summary['point_sign_oppositions']} |",
        f"| nominal inversions (both state-cluster rowwise CIs separated) | {summary['nominal_inversions']} |",
        f"| both max-T simultaneous CIs separated | {summary['max_t_both_ci_separated']} |",
        f"| benchmark contrasts significant after Holm | {summary['bench_holm_significant']} |",
        f"| field contrasts significant after Holm | {summary['field_holm_significant']} |",
        f"| opposite-sign contrasts Holm-significant on both sides | {summary['holm_both_sides_significant']} |",
        f"| family-wise-surviving inversions, total | {summary['familywise_surviving_inversions']} |",
        f"| evidence-backed nondegenerate survivors | {summary['evidence_backed_familywise_surviving_inversions']} |",
        f"| convention-driven zero-variance survivors | {summary['convention_driven_zero_variance_familywise_surviving_inversions']} |",
        f"| registered candidates surviving family-wise | {summary['registered_candidate_familywise_survivors']} of {summary['registered_candidates']} |",
        "",
    ]
    before_after = payload.get("before_after")
    if before_after:
        lines.extend(
            [
                "## Before / after (shipped cell-and-seed design vs. initial-state unit)",
                "",
                "| quantity | shipped design | initial-state unit |",
                "|---|---:|---:|",
            ]
        )
        for key, pair in before_after["summary"].items():
            lines.append(f"| {key.replace('_', ' ')} | {pair['before']} | {pair['after']} |")
        crit = before_after["max_t_critical_values"]
        lines.append(
            f"| max-T critical value (bench / field) | {crit['before']['bench']:.4f} / "
            f"{crit['before']['reference_reached_field']:.4f} | {crit['after']['bench']:.4f} / "
            f"{crit['after']['reference_reached_field']:.4f} |"
        )
        lines.extend(["", "### Contrasts whose class changed", ""])
        if before_after["class_changed_contrasts"]:
            lines.extend(
                [
                    "| task | contrast | nominal before -> after | familywise before -> after | class before -> after |",
                    "|---:|---|---|---|---|",
                ]
            )
            for row in before_after["class_changed_contrasts"]:
                lines.append(
                    f"| {row['task']} | {row['direction']} | "
                    f"{_yes(row['nominal_inversion_before'])} -> {_yes(row['nominal_inversion_after'])} | "
                    f"{_yes(row['familywise_survives_before'])} -> {_yes(row['familywise_survives_after'])} | "
                    f"{row['survivor_evidence_class_before']} -> {row['survivor_evidence_class_after']} |"
                )
        else:
            lines.append("No contrast changed nominal, family-wise, or evidence class.")
        lines.append("")
    lines.extend(
        [
            "## Six registered candidates",
            "",
            "| task | contrast | Delta_B rowwise 95% CI | Delta_F rowwise 95% CI | max-T Delta_B CI | max-T Delta_F CI | bench Holm p | field Holm p | nominal | familywise | class |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for row in payload["candidates"]:
        lines.append(
            f"| {row['task']} | {row['direction']} | "
            f"{_metric_cell(row['bench'], 'rowwise_ci_95')} | "
            f"{_metric_cell(row['reference_reached_field'], 'rowwise_ci_95')} | "
            f"{_format_interval(row['bench']['simultaneous_ci_95'])} | "
            f"{_format_interval(row['reference_reached_field']['simultaneous_ci_95'])} | "
            f"{_holm_p_cell(row['bench'])} | {_holm_p_cell(row['reference_reached_field'])} | "
            f"{_yes(row['nominal_inversion'])} | {_yes(row['familywise_survives'])} | "
            f"{row['survivor_evidence_class']} |"
        )
    lines.extend(
        [
            "",
            f"## Full {len(payload['contrasts'])}-contrast log",
            "",
            "| task | contrast | mask n | Delta_B rowwise 95% CI | Delta_F rowwise 95% CI | opposite signs | nominal | max-T both | bench Holm p | field Holm p | familywise | class |",
            "|---:|---|---:|---:|---:|---|---|---|---:|---:|---|---|",
        ]
    )
    for row in payload["contrasts"]:
        lines.append(
            f"| {row['task']} | {row['direction']} | {row['reference_mask_size']} | "
            f"{_metric_cell(row['bench'], 'rowwise_ci_95')} | "
            f"{_metric_cell(row['reference_reached_field'], 'rowwise_ci_95')} | "
            f"{_yes(row['point_sign_opposition'])} | {_yes(row['nominal_inversion'])} | "
            f"{_yes(row['max_t_both_ci_separated'])} | {_holm_p_cell(row['bench'])} | "
            f"{_holm_p_cell(row['reference_reached_field'])} | {_yes(row['familywise_survives'])} | "
            f"{row['survivor_evidence_class']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            (
                "These intervals estimate initial-state sampling variation (with "
                "evaluation-seed variation crossed) on the fixed realized reference "
                "masks; they do not estimate variation over unseen offset cells. "
                "New-cell/new-seed replication remains the confirmatory method."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _interval_text(interval: Sequence[float] | None) -> str:
    if interval is None:
        return "undefined"
    return _format_interval(interval)


def field_contrast_markdown(payload: Mapping) -> str:
    metadata = payload["metadata"]
    bootstrap = payload["bootstrap"]
    lines = [
        "# Paired contrast intervals under the initial-state sampling unit",
        "",
        (
            "Same quoted contrasts and point estimates as `field_contrast_intervals.md`; "
            "the intervals now resample the task's 20 initial states as paired clusters "
            "(shared by every cell, evaluation-seed slot, and policy) with evaluation-seed "
            "slots crossed, on the fixed realized `tau=0.75` reference mask. The shipped "
            "design resampled certified cells (field) or the three seed labels (benchmark)."
        ),
        "",
        f"Episodes: `{metadata['episodes_file']}` (sha256 `{metadata['episodes_sha256']}`). "
        f"Bootstrap: {bootstrap['replicates']:,} replicates, seed `{bootstrap['random_seed']}`.",
        "",
        "| task | contrast | role | Delta_B | Delta_B state-cluster 95% CI | Delta_B shipped CI | Delta_F | Delta_F state-cluster 95% CI | Delta_F shipped CI | mask n |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["contrasts"]:
        bench = row["bench"]
        field = row["certified_field"]
        field_point = "undefined" if field["point_estimate"] is None else f"{field['point_estimate']:+.3f}"
        lines.append(
            f"| {row['task']} | {row['direction']} | {row['role']} | {bench['point_estimate']:+.3f} | "
            f"{_interval_text(bench['ci_95'])} | {_interval_text(bench['cell_seed_design_ci_95'])} | "
            f"{field_point} | {_interval_text(field['ci_95'])} | "
            f"{_interval_text(field['cell_seed_design_ci_95'])} | {field['certified_count']} |"
        )
    lines.extend(
        [
            "",
            "## Registered inversion candidates",
            "",
            "| task | contrast | directionally inverted | significance (state-cluster) | significance (shipped) | verdict (state-cluster) | verdict (shipped) |",
            "|---:|---|---|---|---|---|---|",
        ]
    )
    for row in payload["inversion_summary"]:
        lines.append(
            f"| {row['task']} | {row['direction']} | {row['directionally_inverted']} | "
            f"{row['significance']} | {row['cell_seed_design_significance']} | "
            f"{row['verdict']} | {row['cell_seed_design_verdict']} |"
        )
    counts = payload["inversion_verdict_counts"]
    lines.extend(
        [
            "",
            "Verdict counts (state-cluster): "
            + ", ".join(f"{label} {count}" for label, count in counts.items())
            + ".",
            "",
        ]
    )
    return "\n".join(lines)


def _latex_signed(value: float) -> str:
    return f"${value:+.3f}$"


def _latex_interval(interval: Sequence[float] | None) -> str:
    if interval is None:
        return "--"
    low, high = interval
    return f"$[{low:+.3f},{high:+.3f}]$"


def _latex_contrast(row: Mapping) -> str:
    try:
        a = LATEX_POLICY[row["policy_a"]]
        b = LATEX_POLICY[row["policy_b"]]
    except KeyError as exc:
        raise StateClusterError(f"no LaTeX form for policy {exc.args[0]!r}") from exc
    text = f"${a}-{b}$"
    if "VLA-JEPA" in (row["policy_a"], row["policy_b"]):
        text += r"\,$\dagger$"
    return text


def field_contrast_latex(payload: Mapping) -> str:
    """The manuscript's `tab:field-intervals` tabular, from the state-cluster intervals.

    Emits the full booktabs tabular (the repository's table-fragment convention;
    the paper wraps it in `table`/`caption`/`label`): one group per task, two
    rows per contrast (reference-reached success, benchmark point), estimate,
    95% state-cluster interval, and whether the interval excludes zero. The
    peer-reference (VLA-JEPA) row carries the manuscript's dagger. An undefined
    field contrast renders as `--` rather than a number.
    """
    metadata = payload["metadata"]
    bootstrap = payload["bootstrap"]
    lines = [
        "% GENERATED by scripts/make_state_cluster_inversion.py; do not hand-edit.",
        (
            f"% sampling unit: {bootstrap['certified_field']} "
            f"({bootstrap['randomness']}; {bootstrap['quantile']})"
        ),
        f"% input_sha256 {metadata['episodes_file']} {metadata['episodes_sha256']}",
    ]
    for name, digest in sorted(metadata.get("input_sha256s", {}).items()):
        lines.append(f"% input_sha256 {name} {digest}")
    lines += [
        r"\begin{tabular}{cllrrc}",
        r"  \toprule",
        r"  Task & Contrast ($A-B$) & Metric & Estimate & 95\% CI & Excl.\ 0 \\",
        r"  \midrule",
    ]
    previous_task = None
    for row in payload["contrasts"]:
        if previous_task is not None and row["task"] != previous_task:
            lines.append(r"  \midrule")
        previous_task = row["task"]
        contrast = _latex_contrast(row)
        for side in ("certified_field", "bench"):
            block = row[side]
            defined = block.get("defined", block.get("point_estimate") is not None)
            if defined and block["point_estimate"] is not None:
                estimate = _latex_signed(block["point_estimate"])
                interval = _latex_interval(block["ci_95"])
                excludes = "yes" if block["excludes_zero"] else "no"
            else:
                estimate, interval, excludes = "--", "--", "--"
            lines.append(
                f"  {row['task']} & {contrast} & {LATEX_METRIC[side]} & {estimate} & {interval} & {excludes} \\\\"
            )
    lines += [r"  \bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def inversion_summary_latex(payload: Mapping) -> str:
    """The main-text `tab:inversions` tabular from the state-cluster intervals,
    in the shipped fragment's exact layout:
    `{clccc}`, `Task & Inverted pair ($A$ vs. $B$) & Delta B (95% CI) & Delta F^cert
    (95% CI) & Verdict`, `\\addlinespace[2pt]` between task groups, `$+0.217$
    $[+0.050, +0.383]$` cells, and the shipped verdict rule (`both-sides` when both
    rowwise intervals exclude zero, else `directional`). Rows are the registered
    inversion candidates (`inversion_summary`), joined to `contrasts` by id.
    """
    metadata = payload["metadata"]
    bootstrap = payload["bootstrap"]
    by_id = {row["id"]: row for row in payload["contrasts"]}

    def estimate_ci(metric: Mapping) -> str:
        if metric.get("point_estimate") is None or metric.get("ci_95") is None:
            return "--"
        low, high = metric["ci_95"]
        return f"${metric['point_estimate']:+.3f}$ $[{low:+.3f}, {high:+.3f}]$"

    lines = [
        "% GENERATED by scripts/make_state_cluster_inversion.py; do not hand-edit.",
        (
            f"% sampling unit: {bootstrap['certified_field']} "
            f"({bootstrap['randomness']}; {bootstrap['quantile']})"
        ),
        f"% input_sha256 {metadata['episodes_file']} {metadata['episodes_sha256']}",
    ]
    for name, digest in sorted(metadata.get("input_sha256s", {}).items()):
        lines.append(f"% input_sha256 {name} {digest}")
    lines += [
        r"\begin{tabular}{clccc}",
        r"\toprule",
        r"Task & Inverted pair ($A$ vs. $B$) & $\Delta B$ (95\% CI) & $\Delta F^{\mathrm{cert}}$ (95\% CI) & Verdict \\",
        r"\midrule",
    ]
    previous_task = None
    for row in payload["inversion_summary"]:
        if row["id"] not in by_id:
            raise StateClusterError(f"inversion candidate {row['id']!r} has no contrast row")
        contrast = by_id[row["id"]]
        if previous_task is not None and row["task"] != previous_task:
            lines.append(r"\addlinespace[2pt]")
        try:
            pair = f"{LATEX_POLICY_TEXT[row['policy_a']]} vs. {LATEX_POLICY_TEXT[row['policy_b']]}"
        except KeyError as exc:
            raise StateClusterError(f"no LaTeX form for policy {exc.args[0]!r}") from exc
        lines.append(
            f"{row['task']} & {pair} & {estimate_ci(contrast['bench'])} & "
            f"{estimate_ci(contrast['certified_field'])} & {row['verdict']} \\\\"
        )
        previous_task = row["task"]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def generate_artifacts(
    task0_paths: Sequence[Path],
    multitask_paths: Mapping[int, Path],
    episodes_path: Path,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    random_seed: int = DEFAULT_BOOTSTRAP_SEED,
    before_familywise_path: Path | None = None,
    before_contrasts_path: Path | None = None,
) -> tuple[dict[str, str], dict]:
    source = _load_sources(task0_paths, multitask_paths)
    tensor_info = load_episode_tensors(episodes_path, source)
    payloads = build_payloads(
        source,
        tensor_info,
        replicates,
        random_seed,
        _load_json(before_familywise_path),
        _load_json(before_contrasts_path),
    )

    def dump(payload: Mapping) -> str:
        return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    tau_note = (
        "> Re-emitted under the initial-state sampling unit for dated traceability. "
        "This table reports point estimates only and carries no interval, so it is "
        "unchanged by the sampling unit.\n\n"
    )
    artifacts = {
        f"inversion_multiplicity_{OUTPUT_DATE}.json": dump(payloads["familywise"]),
        f"inversion_multiplicity_{OUTPUT_DATE}.md": familywise_markdown(payloads["familywise"]),
        f"field_contrast_intervals_{OUTPUT_DATE}.json": dump(payloads["field_contrasts"]),
        f"field_contrast_intervals_{OUTPUT_DATE}.md": field_contrast_markdown(
            payloads["field_contrasts"]
        ),
        f"field_contrast_intervals_{OUTPUT_DATE}.tex": field_contrast_latex(
            payloads["field_contrasts"]
        ),
        f"inversion_summary_{OUTPUT_DATE}.tex": inversion_summary_latex(
            payloads["field_contrasts"]
        ),
        f"tau_sensitivity_{OUTPUT_DATE}.json": dump(payloads["tau"]),
        f"tau_sensitivity_{OUTPUT_DATE}.md": tau_note + tau_markdown(payloads["tau"]),
    }
    return artifacts, payloads


def write_artifacts(artifacts: Mapping[str, str], output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_NAMES:
        (output_dir / name).write_text(artifacts[name])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--episodes", type=Path, default=None)
    parser.add_argument("--bootstrap-replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--before-familywise", type=Path, default=None)
    parser.add_argument("--before-contrasts", type=Path, default=None)
    parser.add_argument("--no-before", action="store_true", help="skip the shipped-design comparison")
    for task_id in MULTITASK_IDS:
        parser.add_argument(f"--task{task_id}", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    task_paths = default_multitask_paths(args.results_dir)
    for task_id in MULTITASK_IDS:
        override = getattr(args, f"task{task_id}")
        if override is not None:
            task_paths[task_id] = override
    episodes = args.episodes or (args.results_dir / DEFAULT_EPISODES_FILENAME)
    before_familywise = None if args.no_before else (
        args.before_familywise or args.results_dir / SHIPPED_FAMILYWISE
    )
    before_contrasts = None if args.no_before else (
        args.before_contrasts or args.results_dir / SHIPPED_CONTRASTS
    )
    try:
        artifacts, payloads = generate_artifacts(
            default_input_paths(args.results_dir),
            task_paths,
            episodes,
            args.bootstrap_replicates,
            args.bootstrap_seed,
            before_familywise,
            before_contrasts,
        )
        write_artifacts(artifacts, args.output_dir)
    except (CertificationDataError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    summary = payloads["familywise"]["summary"]
    print(
        "sampling_unit=initial_state contrasts={total_contrasts} nominal={nominal_inversions} "
        "familywise={familywise_surviving_inversions} evidence_backed="
        "{evidence_backed_familywise_surviving_inversions} registered_survivors="
        "{registered_candidate_familywise_survivors}".format(**summary)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
