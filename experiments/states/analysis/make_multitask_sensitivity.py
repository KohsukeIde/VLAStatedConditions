#!/usr/bin/env python3
"""Build ten-task tau-sensitivity and paired contrast-interval outputs.

The certified-field bootstrap is exact: certified cells are resampled as paired
clusters while all three seed strata are retained.  The benchmark contains only
one cell, so its interval uses the exact paired-seed bootstrap instead of
reporting a degenerate cell-bootstrap interval.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from certification_data import (
    CANONICAL_CELLS,
    EPISODES_PER_CELL,
    OFF_SUPPORT_CELLS,
    POLICY_ORDER,
    SEEDS,
    CertificationDataError,
    default_input_paths,
    parse_result_files,
    policy_matrix,
    round_float,
    sample_sd,
    validate_complete,
)
from make_multitask_certification_table import (
    CELL_SHORT_NAMES,
    MULTITASK_IDS,
    TASK_IDS,
    _matrix_from_multitask,
    default_multitask_paths,
    parse_multitask_file,
    validate_multitask_complete,
)


RESULTS_DIR = Path("results")
OUTPUT_NAMES = (
    "tau_sensitivity.json",
    "tau_sensitivity.md",
    "field_contrast_intervals.json",
    "field_contrast_intervals.md",
    # Renamed 2026-09-06: this fragment resamples certified cells / seed labels
    # (the pre-fix design) and is kept ONLY for the before/after comparison in
    # `make_state_cluster_inversion.py`. The manuscript's `tab:inversions` is
    # \input from the dated state-cluster fragment `inversion_summary_<date>.tex`.
    "inversion_summary_cell_enumeration.tex",
)
TAUS = (0.5, 0.75, 0.9)
CANONICAL_TAU = 0.75
PRIMARY_WITNESS = "primary_witness"
LOWO = "lowo"

# The first two are the flagged instances in compression_pairs.json.  The
# task-1 pair is reported separately because it is the exact benchmark top tie
# quoted in the multi-task hero figure.
COMPRESSION_PAIRS = (
    ("task0_pi05_minus_smolvla", "0", "pi0.5", "SmolVLA"),
    ("task0_vlajepa_minus_pi05", "0", "VLA-JEPA", "pi0.5"),
)
TASK1_TOP_PAIR = ("task1_vlajepa_minus_pi05", "1", "VLA-JEPA", "pi0.5")

QUOTED_CONTRASTS = (
    ("task0_pi05_minus_smolvla", "0", "pi0.5", "SmolVLA", "task 0 compression pair"),
    ("task1_vlajepa_minus_pi05", "1", "VLA-JEPA", "pi0.5", "task 1 benchmark top tie"),
    ("task2_pi05_minus_pi0", "2", "pi0.5", "pi0", "task 2 ordering inversion"),
    (
        "task2_pi05_minus_smolvlap",
        "2",
        "pi0.5",
        "SmolVLA+",
        "task 2 ordering inversion",
    ),
    ("task2_pi05_minus_smolvla", "2", "pi0.5", "SmolVLA", "task 2 top-field contrast"),
    (
        "task4_smolvlap_minus_smolvla",
        "4",
        "SmolVLA+",
        "SmolVLA",
        "task 4 ordering-inversion candidate",
    ),
    (
        "task6_smolvlap_minus_pi05",
        "6",
        "SmolVLA+",
        "pi0.5",
        "task 6 ordering-inversion candidate",
    ),
    (
        "task9_smolvla_minus_pi05",
        "9",
        "SmolVLA",
        "pi0.5",
        "task 9 ordering-inversion candidate",
    ),
    (
        "task9_smolvlap_minus_pi05",
        "9",
        "SmolVLA+",
        "pi0.5",
        "task 9 ordering-inversion candidate",
    ),
)

INVERSION_CANDIDATES = (
    ("task2_pi05_minus_pi0", "2", "pi0.5", "pi0"),
    ("task2_pi05_minus_smolvlap", "2", "pi0.5", "SmolVLA+"),
    ("task4_smolvlap_minus_smolvla", "4", "SmolVLA+", "SmolVLA"),
    ("task6_smolvlap_minus_pi05", "6", "SmolVLA+", "pi0.5"),
    ("task9_smolvla_minus_pi05", "9", "SmolVLA", "pi0.5"),
    ("task9_smolvlap_minus_pi05", "9", "SmolVLA+", "pi0.5"),
)
INVERSION_IDS = frozenset(row[0] for row in INVERSION_CANDIDATES)


class MultiTaskSensitivityError(CertificationDataError):
    """Raised when a sensitivity or interval contract is not satisfied."""


def _tau_key(tau: float) -> str:
    return f"{tau:.2f}"


def _cells_payload(cells: Sequence[tuple[float, float]]) -> list[dict]:
    return [
        {"cell": CELL_SHORT_NAMES[cell], "dx": cell[0], "dy": cell[1]}
        for cell in cells
    ]


def _mask_names(mask: Mapping) -> str:
    names = [row["cell"] for row in mask["certified_cells"]]
    return "{" + ", ".join(names) + "}" if names else "empty"


def _status(value: bool | None) -> str:
    if value is None:
        return "undefined"
    return "YES" if value else "NO"


def _aggregate_boolean(values: Sequence[bool | None]) -> bool | None:
    if any(value is False for value in values):
        return False
    if all(value is True for value in values):
        return True
    return None


def certified_field_metric(
    matrix: np.ndarray, cells: Sequence[tuple[float, float]]
) -> dict:
    """Aggregate a certified field; an empty mask is undefined, never zero."""

    matrix = np.asarray(matrix, dtype=float)
    expected_shape = (len(SEEDS), len(CANONICAL_CELLS))
    if matrix.shape != expected_shape:
        raise MultiTaskSensitivityError(
            f"expected matrix shape {expected_shape}, got {matrix.shape}"
        )
    if not cells:
        return {
            "defined": False,
            "per_seed": [None for _ in SEEDS],
            "mean": None,
            "sd": None,
            "cells": 0,
            "undefined_reason": "certified mask is empty",
        }
    indices = [CANONICAL_CELLS.index(cell) for cell in cells]
    values = np.mean(matrix[:, indices], axis=1)
    return {
        "defined": True,
        "per_seed": [round_float(value) for value in values],
        "mean": round_float(np.mean(values)),
        "sd": round_float(sample_sd(values)),
        "cells": len(cells),
        "undefined_reason": None,
    }


def _mask_payload(
    tau: float,
    cells: Sequence[tuple[float, float]],
    witness_means: Mapping[tuple[float, float], float],
    witnesses: Mapping[tuple[float, float], Sequence[str]] | None = None,
) -> dict:
    certified_set = set(cells)
    decisions = []
    for cell in OFF_SUPPORT_CELLS:
        row = {
            "cell": CELL_SHORT_NAMES[cell],
            "dx": cell[0],
            "dy": cell[1],
            "witness_mean": round_float(witness_means[cell]),
            "certified": cell in certified_set,
        }
        if witnesses is not None:
            row["best_other_witnesses"] = list(witnesses[cell])
        decisions.append(row)
    return {
        "tau": tau,
        "threshold_rule": f"witness three-seed mean >= {tau:g}",
        "certified_cells": _cells_payload(cells),
        "certified_count": len(cells),
        "uncertified_count": len(OFF_SUPPORT_CELLS) - len(cells),
        "cell_decisions": decisions,
    }


def _primary_variant(
    task_id: str,
    matrices: Mapping[str, np.ndarray],
    tau: float,
) -> dict:
    del task_id
    witness_matrix = matrices["VLA-JEPA"]
    witness_means = {
        cell: float(np.mean(witness_matrix[:, CANONICAL_CELLS.index(cell)]))
        for cell in OFF_SUPPORT_CELLS
    }
    cells = tuple(cell for cell in OFF_SUPPORT_CELLS if witness_means[cell] >= tau)
    return {
        "label": "primary witness",
        "source_variant": "vlajepa_witness",
        "witness": "VLA-JEPA",
        "witness_ranked": False,
        "mask": _mask_payload(tau, cells, witness_means),
        "certified_fields": {
            policy: certified_field_metric(matrices[policy], cells)
            for policy in POLICY_ORDER
        },
    }


def _lowo_row_mask(
    matrices: Mapping[str, np.ndarray], target_policy: str, tau: float
) -> tuple[tuple[tuple[float, float], ...], dict, dict]:
    means = {policy: np.mean(matrix, axis=0) for policy, matrix in matrices.items()}
    cells = []
    witness_means: dict[tuple[float, float], float] = {}
    witnesses: dict[tuple[float, float], tuple[str, ...]] = {}
    for cell in OFF_SUPPORT_CELLS:
        cell_index = CANONICAL_CELLS.index(cell)
        candidates = [policy for policy in POLICY_ORDER if policy != target_policy]
        best = max(float(means[policy][cell_index]) for policy in candidates)
        best_policies = tuple(
            policy
            for policy in candidates
            if np.isclose(float(means[policy][cell_index]), best, atol=1e-12)
        )
        if target_policy in best_policies:
            raise MultiTaskSensitivityError("LOWO selected its target as a witness")
        witness_means[cell] = best
        witnesses[cell] = best_policies
        if best >= tau:
            cells.append(cell)
    return tuple(cells), witness_means, witnesses


def _lowo_variant(matrices: Mapping[str, np.ndarray], tau: float) -> dict:
    row_masks = {}
    fields = {}
    for policy in POLICY_ORDER:
        cells, witness_means, witnesses = _lowo_row_mask(matrices, policy, tau)
        row_masks[policy] = _mask_payload(tau, cells, witness_means, witnesses)
        fields[policy] = certified_field_metric(matrices[policy], cells)
    return {
        "label": "leave-one-witness-out",
        "source_variant": "lowo",
        "witness": "per-cell best other policy",
        "witness_ranked": True,
        "row_masks": row_masks,
        "certified_fields": fields,
    }


def _load_sources(
    task0_paths: Sequence[Path],
    multitask_paths: Mapping[int, Path],
) -> dict:
    parsed0 = parse_result_files(task0_paths)
    indexed0 = validate_complete(parsed0.accepted)
    if set(multitask_paths) != set(MULTITASK_IDS):
        raise MultiTaskSensitivityError(
            f"task paths {sorted(multitask_paths)} do not match {list(MULTITASK_IDS)}"
        )
    parsed_tasks = {}
    indexed_tasks = {}
    for task_id in MULTITASK_IDS:
        parsed = parse_multitask_file(multitask_paths[task_id], expected_task=task_id)
        parsed_tasks[task_id] = parsed
        indexed_tasks[task_id] = validate_multitask_complete(parsed)

    matrices = {
        "0": {policy: policy_matrix(indexed0, policy) for policy in POLICY_ORDER}
    }
    matrices.update(
        {
            str(task_id): {
                policy: _matrix_from_multitask(indexed_tasks[task_id], policy)
                for policy in POLICY_ORDER
            }
            for task_id in MULTITASK_IDS
        }
    )
    hashes: dict[str, str] = {}
    source_hash_groups = [parsed0.input_sha256s]
    source_hash_groups.extend(
        parsed_tasks[task_id].input_sha256s for task_id in MULTITASK_IDS
    )
    for source_hashes in source_hash_groups:
        for filename, digest in source_hashes.items():
            if filename in hashes and hashes[filename] != digest:
                raise MultiTaskSensitivityError(
                    f"duplicate input basename with different SHA: {filename}"
                )
            hashes[filename] = digest
    accepted_rows = {"task0": len(parsed0.accepted)}
    rejected_rows = {"task0": parsed0.rejection_summary()}
    for task_id in MULTITASK_IDS:
        accepted_rows[f"task{task_id}"] = len(parsed_tasks[task_id].accepted)
        rejected_rows[f"task{task_id}"] = parsed_tasks[task_id].rejection_summary()
    accepted_rows["total"] = sum(accepted_rows.values())
    metadata = {
        "episodes_per_cell": EPISODES_PER_CELL,
        "seeds": list(SEEDS),
        "task_ids": list(TASK_IDS),
        "accepted_rows": accepted_rows,
        "rejected_rows": rejected_rows,
        "input_sha256s": dict(sorted(hashes.items())),
    }
    return {
        "matrices": matrices,
        "metadata": metadata,
    }


def _field_mean(task: Mapping, variant: str, policy: str) -> float | None:
    return task["variants"][variant]["certified_fields"][policy]["mean"]


def _bench_mean(matrices: Mapping[str, np.ndarray], policy: str) -> float:
    return round_float(np.mean(matrices[policy][:, 0]))


def _compression_check(
    pair_id: str,
    task_id: str,
    policy_a: str,
    policy_b: str,
    task: Mapping,
    matrices: Mapping[str, np.ndarray],
    variant: str,
) -> dict:
    bench_a = _bench_mean(matrices, policy_a)
    bench_b = _bench_mean(matrices, policy_b)
    field_a = _field_mean(task, variant, policy_a)
    field_b = _field_mean(task, variant, policy_b)
    if field_a is None or field_b is None:
        return {
            "id": pair_id,
            "task": int(task_id),
            "policy_a": policy_a,
            "policy_b": policy_b,
            "bench_difference_a_minus_b": round_float(bench_a - bench_b),
            "certified_field_difference_a_minus_b": None,
            "survives": None,
            "state": "undefined",
            "undefined_reason": "at least one row-wise certified mask is empty",
        }
    bench_difference = round_float(bench_a - bench_b)
    field_difference = round_float(field_a - field_b)
    survives = abs(field_difference) > abs(bench_difference)
    return {
        "id": pair_id,
        "task": int(task_id),
        "policy_a": policy_a,
        "policy_b": policy_b,
        "bench_difference_a_minus_b": bench_difference,
        "certified_field_difference_a_minus_b": field_difference,
        "survives": bool(survives),
        "state": "yes" if survives else "no",
        "undefined_reason": None,
    }


def _task2_inversion(task: Mapping, matrices: Mapping[str, np.ndarray], variant: str) -> dict:
    policy = "pi0.5"
    comparisons = []
    for competitor in ("SmolVLA+", "pi0"):
        field = _field_mean(task, variant, policy)
        competitor_field = _field_mean(task, variant, competitor)
        if field is None or competitor_field is None:
            survives = None
        else:
            survives = bool(
                _bench_mean(matrices, policy) < _bench_mean(matrices, competitor)
                and field > competitor_field
            )
        comparisons.append(
            {
                "lower_bench_policy": policy,
                "higher_bench_policy": competitor,
                "bench": {
                    policy: _bench_mean(matrices, policy),
                    competitor: _bench_mean(matrices, competitor),
                },
                "certified_field": {policy: field, competitor: competitor_field},
                "ordering_inverted": survives,
                "state": _status(survives).lower(),
            }
        )
    survives = _aggregate_boolean([row["ordering_inverted"] for row in comparisons])
    return {
        "claim": "pi0.5 is lower at bench but higher on the certified field than SmolVLA+ and pi0",
        "survives": survives,
        "state": _status(survives).lower(),
        "comparisons": comparisons,
    }


def _ordering_inversion_check(
    pair_id: str,
    task_id: str,
    policy_a: str,
    policy_b: str,
    task: Mapping,
    matrices: Mapping[str, np.ndarray],
    variant: str,
) -> dict:
    bench_difference = round_float(
        _bench_mean(matrices, policy_a) - _bench_mean(matrices, policy_b)
    )
    field_a = _field_mean(task, variant, policy_a)
    field_b = _field_mean(task, variant, policy_b)
    if field_a is None or field_b is None:
        field_difference = None
        survives = None
    else:
        field_difference = round_float(field_a - field_b)
        survives = bool(bench_difference * field_difference < 0.0)
    return {
        "id": pair_id,
        "task": int(task_id),
        "policy_a": policy_a,
        "policy_b": policy_b,
        "bench_difference_a_minus_b": bench_difference,
        "certified_field_difference_a_minus_b": field_difference,
        "survives": survives,
        "state": _status(survives).lower(),
    }


def build_tau_sensitivity(source: Mapping) -> dict:
    records = {}
    for tau in TAUS:
        tasks = {}
        for task_number in TASK_IDS:
            task_id = str(task_number)
            matrices = source["matrices"][task_id]
            tasks[task_id] = {
                "variants": {
                    PRIMARY_WITNESS: _primary_variant(task_id, matrices, tau),
                    LOWO: _lowo_variant(matrices, tau),
                }
            }
        claims = {}
        for variant in (PRIMARY_WITNESS, LOWO):
            compression = [
                _compression_check(
                    pair_id,
                    task_id,
                    policy_a,
                    policy_b,
                    tasks[task_id],
                    source["matrices"][task_id],
                    variant,
                )
                for pair_id, task_id, policy_a, policy_b in COMPRESSION_PAIRS
            ]
            top_id, top_task, top_a, top_b = TASK1_TOP_PAIR
            top_pair = _compression_check(
                top_id,
                top_task,
                top_a,
                top_b,
                tasks[top_task],
                source["matrices"][top_task],
                variant,
            )
            inversion_candidates = [
                _ordering_inversion_check(
                    pair_id,
                    task_id,
                    policy_a,
                    policy_b,
                    tasks[task_id],
                    source["matrices"][task_id],
                    variant,
                )
                for pair_id, task_id, policy_a, policy_b in INVERSION_CANDIDATES
            ]
            claims[variant] = {
                "task2_ordering_inversion": _task2_inversion(
                    tasks["2"], source["matrices"]["2"], variant
                ),
                "compression_pairs": {
                    "definition": "absolute certified-field gap exceeds absolute benchmark-point gap",
                    "pairs": compression,
                    "all_survive": _aggregate_boolean(
                        [row["survives"] for row in compression]
                    ),
                    "all_defined_pairs_survive": all(
                        row["survives"] is not False
                        for row in compression
                        if row["survives"] is not None
                    ),
                    "undefined_pair_ids": [
                        row["id"] for row in compression if row["survives"] is None
                    ],
                },
                "task1_top_pair": top_pair,
                "inversion_candidates": {
                    "definition": "benchmark and certified-field differences have opposite nonzero signs",
                    "pairs": inversion_candidates,
                    "all_survive": _aggregate_boolean(
                        [row["survives"] for row in inversion_candidates]
                    ),
                    "undefined_pair_ids": [
                        row["id"]
                        for row in inversion_candidates
                        if row["survives"] is None
                    ],
                },
            }
        records[_tau_key(tau)] = {"tau": tau, "tasks": tasks, "claims": claims}
    return {
        "schema": "libero-multitask-tau-sensitivity-v2",
        "metadata": dict(source["metadata"]),
        "definitions": {
            "primary_witness": "VLA-JEPA peer reference on every LIBERO-Object task",
            "lowo": "row-wise leave-one-witness-out using the best other policy at each cell",
            "certified_field": "per-seed mean over the row's certified off-support cells",
            "empty_mask": "undefined (JSON null), never imputed as zero",
        },
        "policy_order": list(POLICY_ORDER),
        "taus": list(TAUS),
        "records": records,
    }


def _inverse_ecdf_quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise MultiTaskSensitivityError("cannot take a quantile of an empty bootstrap")
    index = max(0, math.ceil(probability * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def _exact_resample_means(values: np.ndarray, axis: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    size = values.shape[axis]
    if size <= 0:
        return np.asarray([], dtype=float)
    means = [
        float(np.mean(np.take(values, indices, axis=axis)))
        for indices in itertools.product(range(size), repeat=size)
    ]
    return np.asarray(means, dtype=float)


def _ci_payload(distribution: np.ndarray) -> tuple[list[float], bool]:
    lower = _inverse_ecdf_quantile(distribution, 0.025)
    upper = _inverse_ecdf_quantile(distribution, 0.975)
    interval = [round_float(lower), round_float(upper)]
    return interval, bool(lower > 0.0 or upper < 0.0)


def paired_field_contrast(
    matrix_a: np.ndarray,
    matrix_b: np.ndarray,
    cells: Sequence[tuple[float, float]],
) -> dict:
    """Paired field difference with cell-cluster bootstrap and seed strata."""

    matrix_a = np.asarray(matrix_a, dtype=float)
    matrix_b = np.asarray(matrix_b, dtype=float)
    if matrix_a.shape != matrix_b.shape:
        raise MultiTaskSensitivityError(
            f"paired matrices differ in shape: {matrix_a.shape} vs {matrix_b.shape}"
        )
    if not cells:
        return {
            "defined": False,
            "per_seed_differences": [None for _ in SEEDS],
            "point_estimate": None,
            "ci_95": None,
            "excludes_zero": None,
            "certified_cells": [],
            "certified_count": 0,
            "bootstrap_draws": 0,
            "undefined_reason": "certified mask is empty",
        }
    indices = [CANONICAL_CELLS.index(cell) for cell in cells]
    differences = matrix_a[:, indices] - matrix_b[:, indices]
    per_seed = np.mean(differences, axis=1)
    bootstrap = _exact_resample_means(differences, axis=1)
    interval, excludes_zero = _ci_payload(bootstrap)
    return {
        "defined": True,
        "per_seed_differences": [round_float(value) for value in per_seed],
        "point_estimate": round_float(np.mean(differences)),
        "ci_95": interval,
        "excludes_zero": excludes_zero,
        "certified_cells": _cells_payload(cells),
        "certified_count": len(cells),
        "bootstrap_draws": int(len(bootstrap)),
        "undefined_reason": None,
    }


def paired_bench_contrast(matrix_a: np.ndarray, matrix_b: np.ndarray) -> dict:
    """Paired benchmark difference with exact seed bootstrap."""

    differences = np.asarray(matrix_a, dtype=float)[:, 0] - np.asarray(
        matrix_b, dtype=float
    )[:, 0]
    bootstrap = _exact_resample_means(differences, axis=0)
    interval, excludes_zero = _ci_payload(bootstrap)
    return {
        "defined": True,
        "per_seed_differences": [round_float(value) for value in differences],
        "point_estimate": round_float(np.mean(differences)),
        "ci_95": interval,
        "excludes_zero": excludes_zero,
        "cells": 1,
        "bootstrap_draws": int(len(bootstrap)),
        "undefined_reason": None,
    }


def inversion_verdict(bench: Mapping, field: Mapping) -> dict:
    """Classify an opposite-sign candidate without conflating direction and CI support."""

    bench_estimate = bench.get("point_estimate")
    field_estimate = field.get("point_estimate")
    if bench_estimate is None or field_estimate is None:
        return {
            "directionally_inverted": None,
            "significance": "undefined",
            "verdict": "none",
        }
    directionally_inverted = bool(float(bench_estimate) * float(field_estimate) < 0.0)
    if not directionally_inverted:
        return {
            "directionally_inverted": False,
            "significance": "none",
            "verdict": "none",
        }
    significant_sides = sum(
        metric.get("excludes_zero") is True for metric in (bench, field)
    )
    significance = {0: "directional", 1: "one-side", 2: "both-sides"}[
        significant_sides
    ]
    return {
        "directionally_inverted": True,
        "significance": significance,
        "verdict": "both-sides" if significant_sides == 2 else "directional",
    }


def build_field_contrasts(source: Mapping, tau_payload: Mapping) -> dict:
    tau_record = tau_payload["records"][_tau_key(CANONICAL_TAU)]
    contrasts = []
    for contrast_id, task_id, policy_a, policy_b, role in QUOTED_CONTRASTS:
        primary = tau_record["tasks"][task_id]["variants"][PRIMARY_WITNESS]
        cells = tuple(
            (float(row["dx"]), float(row["dy"]))
            for row in primary["mask"]["certified_cells"]
        )
        matrices = source["matrices"][task_id]
        field = paired_field_contrast(matrices[policy_a], matrices[policy_b], cells)
        field.update(
            {
                "variant": PRIMARY_WITNESS,
                "source_variant": primary["source_variant"],
                "tau": CANONICAL_TAU,
                "resampling_unit": "paired certified cell cluster",
                "strata": "all seed strata retained in every cell-cluster draw",
            }
        )
        bench = paired_bench_contrast(matrices[policy_a], matrices[policy_b])
        bench.update(
            {
                "resampling_unit": "paired seed",
                "strata": None,
                "note": "the benchmark has one cell, so paired seeds are resampled",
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
    if not INVERSION_IDS.issubset(by_id):
        raise MultiTaskSensitivityError(
            f"missing inversion contrasts: {sorted(INVERSION_IDS - set(by_id))}"
        )
    inversion_summary = []
    for contrast_id, task_id, policy_a, policy_b in INVERSION_CANDIDATES:
        contrast = by_id[contrast_id]
        classification = inversion_verdict(
            contrast["bench"], contrast["certified_field"]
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
    return {
        "schema": "libero-multitask-field-contrast-intervals-v2",
        "metadata": dict(source["metadata"]),
        "bootstrap": {
            "confidence_level": 0.95,
            "randomness": "none; exhaustive bootstrap distributions",
            "quantile": "inverse empirical CDF at 0.025 and 0.975",
            "certified_field": "resample paired certified-cell clusters; retain all seeds as strata",
            "bench": "single-cell special case: resample paired seed differences",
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


def _format_values(values: Sequence[float | None]) -> str:
    return "[" + ", ".join(
        "undefined" if v is None else _format_number(v) for v in values
    ) + "]"


def _format_number(value: float, digits: int = 3, signed: bool = False) -> str:
    quantum = Decimal(1).scaleb(-digits)
    rounded = Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP)
    return format(rounded, f"{'+' if signed else ''}.{digits}f")


def _format_estimate(value: float | None) -> str:
    return "undefined" if value is None else _format_number(value, signed=True)


def _format_interval(interval: Sequence[float] | None) -> str:
    if interval is None:
        return "undefined"
    return (
        f"[{_format_number(interval[0], signed=True)}, "
        f"{_format_number(interval[1], signed=True)}]"
    )


def tau_markdown(payload: Mapping) -> str:
    lines = [
        "<!-- GENERATED by scripts/make_multitask_sensitivity.py; do not hand-edit. -->"
    ]
    for filename, digest in payload["metadata"]["input_sha256s"].items():
        lines.append(f"<!-- input_sha256 {filename} {digest} -->")
    lines.extend(
        [
            "# Multi-task certification tau sensitivity",
            "",
            "Both witness variants are recomputed from the banked raws. Empty masks are **undefined**, never zero.",
            "",
            "## Claim survival",
            "",
            "| tau | variant | task-2 inversion | all six inversion candidates | compression pairs (task 0) | task-1 top pair |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for key in (_tau_key(tau) for tau in TAUS):
        record = payload["records"][key]
        for variant in (PRIMARY_WITNESS, LOWO):
            claims = record["claims"][variant]
            lines.append(
                f"| {record['tau']:.2f} | {variant} | "
                f"{_status(claims['task2_ordering_inversion']['survives'])} | "
                f"{_status(claims['inversion_candidates']['all_survive'])} | "
                f"{_status(claims['compression_pairs']['all_survive'])} | "
                f"{_status(claims['task1_top_pair']['survives'])} |"
            )
    lines.extend(
        [
            "",
            "Compression survives iff the absolute certified-field gap remains larger than the absolute benchmark-point gap. An aggregate is undefined when a constituent LOWO row has an empty mask.",
            "",
            "## Pair survival details",
            "",
            "| tau | variant | pair | benchmark difference | certified-field difference | survives |",
            "|---:|---|---|---:|---:|---:|",
        ]
    )
    for key in (_tau_key(tau) for tau in TAUS):
        record = payload["records"][key]
        for variant in (PRIMARY_WITNESS, LOWO):
            claims = record["claims"][variant]
            pairs = (
                claims["compression_pairs"]["pairs"]
                + [claims["task1_top_pair"]]
                + claims["inversion_candidates"]["pairs"]
            )
            for pair in pairs:
                lines.append(
                    f"| {record['tau']:.2f} | {variant} | {pair['id']} | "
                    f"{_format_estimate(pair['bench_difference_a_minus_b'])} | "
                    f"{_format_estimate(pair['certified_field_difference_a_minus_b'])} | "
                    f"{_status(pair['survives'])} |"
                )
    lines.extend(
        [
            "",
            "## Certified masks and fields",
            "",
            "| tau | task | variant | policy | certified mask | certified field mean | per-seed field | cells |",
            "|---:|---:|---|---|---|---:|---|---:|",
        ]
    )
    for key in (_tau_key(tau) for tau in TAUS):
        record = payload["records"][key]
        for task_number in TASK_IDS:
            task_id = str(task_number)
            task = record["tasks"][task_id]
            for variant in (PRIMARY_WITNESS, LOWO):
                descriptor = task["variants"][variant]
                for policy in POLICY_ORDER:
                    mask = (
                        descriptor["mask"]
                        if variant == PRIMARY_WITNESS
                        else descriptor["row_masks"][policy]
                    )
                    metric = descriptor["certified_fields"][policy]
                    mean = (
                        "undefined"
                        if metric["mean"] is None
                        else _format_number(metric["mean"])
                    )
                    lines.append(
                        f"| {record['tau']:.2f} | {task_id} | {variant} | {policy} | "
                        f"{_mask_names(mask)} | {mean} | {_format_values(metric['per_seed'])} | "
                        f"{metric['cells']} |"
                    )
    lines.append("")
    return "\n".join(lines)


def contrast_markdown(payload: Mapping) -> str:
    lines = [
        "<!-- GENERATED by scripts/make_multitask_sensitivity.py; do not hand-edit. -->"
    ]
    for filename, digest in payload["metadata"]["input_sha256s"].items():
        lines.append(f"<!-- input_sha256 {filename} {digest} -->")
    lines.extend(
        [
            "# Paired certified-field and benchmark contrasts",
            "",
            "Certified-field intervals use the canonical `tau=0.75` primary-witness mask and an exhaustive paired cell-cluster bootstrap with all seed strata retained. Bench is a one-cell special case and uses the exhaustive paired-seed bootstrap. Quantiles use the inverse empirical CDF.",
            "",
            "| task | contrast (A - B) | metric | certified mask | per-seed differences | estimate | 95% CI | excludes 0 |",
            "|---:|---|---|---|---|---:|---:|---:|",
        ]
    )
    for contrast in payload["contrasts"]:
        for metric_name, label in (("certified_field", "field"), ("bench", "bench")):
            metric = contrast[metric_name]
            mask = (
                "{" + ", ".join(row["cell"] for row in metric["certified_cells"]) + "}"
                if metric_name == "certified_field"
                else "{bench}"
            )
            lines.append(
                f"| {contrast['task']} | {contrast['direction']} | {label} | {mask} | "
                f"{_format_values(metric['per_seed_differences'])} | "
                f"{_format_estimate(metric['point_estimate'])} | "
                f"{_format_interval(metric['ci_95'])} | "
                f"{_status(metric['excludes_zero'])} |"
            )
    lines.extend(
        [
            "",
            "## Ordering-inversion verdicts",
            "",
            "`both-sides` means both intervals exclude zero. `one-side` means exactly one interval excludes zero. `directional` means neither excludes zero but the point estimates have opposite signs. The compact paper verdict maps both `one-side` and `directional` to `directional`.",
            "",
            "| task | pair (A - B) | bench estimate and 95% CI | certified-field estimate and 95% CI | significance | paper verdict |",
            "|---:|---|---:|---:|---|---|",
        ]
    )
    for row in payload["inversion_summary"]:
        lines.append(
            f"| {row['task']} | {row['direction']} | "
            f"{_format_estimate(row['bench']['point_estimate'])} {_format_interval(row['bench']['ci_95'])} | "
            f"{_format_estimate(row['certified_field']['point_estimate'])} {_format_interval(row['certified_field']['ci_95'])} | "
            f"{row['significance']} | {row['verdict']} |"
        )
    lines.extend(["", "## Excludes zero", ""])
    for row in payload["exclusion_summary"]["excludes_zero"]:
        lines.append(
            f"- Task {row['task']} {row['direction']} ({row['metric']}): "
            f"{_format_estimate(row['point_estimate'])} {_format_interval(row['ci_95'])}"
        )
    lines.extend(["", "## Does not exclude zero", ""])
    for row in payload["exclusion_summary"]["does_not_exclude_zero"]:
        lines.append(
            f"- Task {row['task']} {row['direction']} ({row['metric']}): "
            f"{_format_estimate(row['point_estimate'])} {_format_interval(row['ci_95'])}"
        )
    lines.append("")
    return "\n".join(lines)


def inversion_summary_latex(payload: Mapping) -> str:
    policy_names = {
        "pi0": r"$\pi_0$",
        "pi0.5": r"$\pi_{0.5}$",
        "SmolVLA": "SmolVLA",
        "SmolVLA+": r"SmolVLA$^{+}$",
        "VLA-JEPA": "VLA-JEPA",
    }

    def estimate_ci(metric: Mapping) -> str:
        return (
            f"${_format_estimate(metric['point_estimate'])}$ "
            f"${_format_interval(metric['ci_95'])}$"
        )

    lines = [
        "% SUPERSEDED for the manuscript by inversion_summary_<date>.tex (state-cluster unit; "
        "scripts/make_state_cluster_inversion.py); cell-enumeration design retained for the "
        "before/after comparison only",
        "% GENERATED by scripts/make_multitask_sensitivity.py; do not hand-edit.",
    ]
    for filename, digest in payload["metadata"]["input_sha256s"].items():
        lines.append(f"% input_sha256 {filename} {digest}")
    lines.extend(
        [
            r"\begin{tabular}{clccc}",
            r"\toprule",
            r"Task & Inverted pair ($A$ vs. $B$) & $\Delta B$ (95\% CI) & $\Delta F^{\mathrm{cert}}$ (95\% CI) & Verdict \\",
            r"\midrule",
        ]
    )
    previous_task = None
    for row in payload["inversion_summary"]:
        if previous_task is not None and row["task"] != previous_task:
            lines.append(r"\addlinespace[2pt]")
        pair = f"{policy_names[row['policy_a']]} vs. {policy_names[row['policy_b']]}"
        lines.append(
            f"{row['task']} & {pair} & {estimate_ci(row['bench'])} & "
            f"{estimate_ci(row['certified_field'])} & {row['verdict']} \\\\"
        )
        previous_task = row["task"]
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def generate_artifacts(
    task0_paths: Sequence[Path],
    multitask_paths: Mapping[int, Path],
) -> tuple[dict[str, str], dict, dict]:
    source = _load_sources(task0_paths, multitask_paths)
    tau_payload = build_tau_sensitivity(source)
    contrast_payload = build_field_contrasts(source, tau_payload)
    artifacts = {
        "tau_sensitivity.json": json.dumps(
            tau_payload, indent=2, sort_keys=True, ensure_ascii=False
        )
        + "\n",
        "tau_sensitivity.md": tau_markdown(tau_payload),
        "field_contrast_intervals.json": json.dumps(
            contrast_payload, indent=2, sort_keys=True, ensure_ascii=False
        )
        + "\n",
        "field_contrast_intervals.md": contrast_markdown(contrast_payload),
        "inversion_summary_cell_enumeration.tex": inversion_summary_latex(contrast_payload),
    }
    return artifacts, tau_payload, contrast_payload


def write_artifacts(artifacts: Mapping[str, str], output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_NAMES:
        (output_dir / name).write_text(artifacts[name])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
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
    try:
        artifacts, tau_payload, _ = generate_artifacts(
            default_input_paths(args.results_dir), task_paths
        )
        write_artifacts(artifacts, args.output_dir)
    except (CertificationDataError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    accepted = tau_payload["metadata"]["accepted_rows"]["total"]
    rejected = sum(
        row["total"] for row in tau_payload["metadata"]["rejected_rows"].values()
    )
    expected_rows = len(TASK_IDS) * len(POLICY_ORDER) * len(SEEDS) * len(CANONICAL_CELLS)
    print(f"accepted rows: {accepted} (expected {expected_rows})")
    print(f"rejected rows (exit != 0): {rejected}")
    for name in OUTPUT_NAMES:
        print(f"wrote {args.output_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
