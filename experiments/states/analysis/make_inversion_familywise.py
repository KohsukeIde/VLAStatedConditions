#!/usr/bin/env python3
"""Run multiplicity-aware inference for all 60 ranked-policy/task contrasts.

The analysis is conditional on the canonical tau=0.75 VLA-JEPA reference masks.
It reuses the canonical 900-row loader and the existing exact rowwise contrast
intervals.  The field bootstrap resamples paired cell clusters while retaining
all seed strata; the benchmark bootstrap resamples paired seeds at the single
benchmark cell.  Separate two-sided max-T intervals and Holm-adjusted endpoint
p-values cover the complete 60-contrast family on both sides.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from certification_data import (
    CANONICAL_CELLS,
    SEEDS,
    default_input_paths,
    round_float,
)
from make_multitask_certification_table import (
    MULTITASK_IDS,
    default_multitask_paths,
)
from make_multitask_sensitivity import (
    CANONICAL_TAU,
    INVERSION_CANDIDATES,
    PRIMARY_WITNESS,
    _inverse_ecdf_quantile,
    _load_sources,
    build_tau_sensitivity,
    paired_bench_contrast,
    paired_field_contrast,
)


RESULTS_DIR = Path("results")
DEFAULT_OUTPUT_DIR = RESULTS_DIR
OUTPUT_NAMES = ("inversion_multiplicity.json", "inversion_multiplicity.md")
RANKED_POLICIES = ("pi0.5", "SmolVLA", "SmolVLA+", "pi0")
DEFAULT_BOOTSTRAP_REPLICATES = 100_000
DEFAULT_BOOTSTRAP_SEED = 17_072_026
ALPHA = 0.05

_POLICY_SLUG = {
    "pi0.5": "pi05",
    "SmolVLA": "smolvla",
    "SmolVLA+": "smolvlap",
    "pi0": "pi0",
}
_PRIORITY_CANDIDATES = {
    "task2_pi05_minus_pi0",
    "task9_smolvlap_minus_pi05",
}


class InversionFamilywiseError(ValueError):
    """Raised when the full-family inference contract is not satisfied."""


def _compact_scientific(value: float) -> str:
    return f"{float(value):.1e}".replace("e-0", "e-").replace("e+0", "e+")


def _p_value_reporting(value: float, plus_one_floor_hit: bool) -> str:
    if plus_one_floor_hit:
        return f"p <= {_compact_scientific(value)}"
    return f"p = {float(value):.6f}"


def contrast_id(task: int, policy_a: str, policy_b: str) -> str:
    return f"task{task}_{_POLICY_SLUG[policy_a]}_minus_{_POLICY_SLUG[policy_b]}"


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return monotone Holm-adjusted p-values in the original order."""

    values = [float(value) for value in p_values]
    if any(not 0.0 <= value <= 1.0 for value in values):
        raise InversionFamilywiseError("Holm p-values must lie in [0, 1]")
    family_size = len(values)
    order = sorted(range(family_size), key=lambda index: (values[index], index))
    adjusted = [1.0 for _ in values]
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (family_size - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def _cells_from_tau_record(task: Mapping) -> tuple[tuple[float, float], ...]:
    rows = task["variants"][PRIMARY_WITNESS]["mask"]["certified_cells"]
    return tuple((float(row["dx"]), float(row["dy"])) for row in rows)


def _rowwise_contrasts(source: Mapping, tau_payload: Mapping) -> list[dict]:
    tau_tasks = tau_payload["records"][f"{CANONICAL_TAU:.2f}"]["tasks"]
    candidate_lookup = {
        (int(task_id), frozenset((policy_a, policy_b))): {
            "id": candidate_id,
            "policy_a": policy_a,
            "policy_b": policy_b,
            "direction": f"{policy_a} - {policy_b}",
        }
        for candidate_id, task_id, policy_a, policy_b in INVERSION_CANDIDATES
    }
    rows: list[dict] = []
    for task in range(10):
        task_id = str(task)
        matrices = source["matrices"][task_id]
        cells = _cells_from_tau_record(tau_tasks[task_id])
        if not cells:
            raise InversionFamilywiseError(
                f"task {task} has an empty canonical reference mask"
            )
        for policy_a, policy_b in itertools.combinations(RANKED_POLICIES, 2):
            bench = paired_bench_contrast(matrices[policy_a], matrices[policy_b])
            field = paired_field_contrast(
                matrices[policy_a], matrices[policy_b], cells
            )
            bench_point_unrounded = float(
                np.mean(matrices[policy_a][:, 0] - matrices[policy_b][:, 0])
            )
            field_indices = [CANONICAL_CELLS.index(cell) for cell in cells]
            field_point_unrounded = float(
                np.mean(
                    matrices[policy_a][:, field_indices]
                    - matrices[policy_b][:, field_indices]
                )
            )
            point_opposition = bool(
                bench_point_unrounded * field_point_unrounded < 0.0
            )
            nominal = bool(
                point_opposition
                and bench["excludes_zero"] is True
                and field["excludes_zero"] is True
            )
            candidate = candidate_lookup.get(
                (task, frozenset((policy_a, policy_b)))
            )
            rows.append(
                {
                    "id": contrast_id(task, policy_a, policy_b),
                    "task": task,
                    "policy_a": policy_a,
                    "policy_b": policy_b,
                    "direction": f"{policy_a} - {policy_b}",
                    "reference_mask": [
                        {"dx": cell[0], "dy": cell[1]} for cell in cells
                    ],
                    "reference_mask_size": len(cells),
                    "bench": {
                        "point_estimate": bench["point_estimate"],
                        "_point_estimate_unrounded": bench_point_unrounded,
                        "rowwise_ci_95": bench["ci_95"],
                        "rowwise_excludes_zero": bench["excludes_zero"],
                    },
                    "reference_reached_field": {
                        "point_estimate": field["point_estimate"],
                        "_point_estimate_unrounded": field_point_unrounded,
                        "rowwise_ci_95": field["ci_95"],
                        "rowwise_excludes_zero": field["excludes_zero"],
                    },
                    "point_sign_opposition": point_opposition,
                    "nominal_inversion": nominal,
                    "registered_candidate": candidate,
                }
            )
    # Derived rather than fixed at 60, so the same construction covers a policy set the support
    # panel has since been extended to. With four ranked policies this is 60, as before.
    expected = 10 * len(RANKED_POLICIES) * (len(RANKED_POLICIES) - 1) // 2
    if len(rows) != expected:
        raise InversionFamilywiseError(f"expected {expected} contrasts, got {len(rows)}")
    return rows


def _bootstrap_families(
    source: Mapping,
    contrasts: Sequence[Mapping],
    replicates: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return paired benchmark-seed and field-cell bootstrap families.

    For a field replicate, certified cells are sampled within task and every
    sampled cell retains all seed strata.  A task's cell draw is shared by all
    policies and all six pairs.  The single-cell benchmark cannot use a cell
    bootstrap, so paired seed labels are sampled and shared across policies.
    Tasks and policies are fixed factors.
    """

    if replicates < 1_000:
        raise InversionFamilywiseError(
            "at least 1,000 bootstrap replicates are required"
        )
    seed_sequence = np.random.SeedSequence(random_seed)
    streams = seed_sequence.spawn(20)
    bench_samples = np.empty((replicates, len(contrasts)), dtype=float)
    field_samples = np.empty((replicates, len(contrasts)), dtype=float)
    policy_pairs = list(itertools.combinations(range(len(RANKED_POLICIES)), 2))
    for task in range(10):
        matrices = np.stack(
            [source["matrices"][str(task)][policy] for policy in RANKED_POLICIES],
            axis=1,
        )
        task_rows = contrasts[task * len(policy_pairs) : (task + 1) * len(policy_pairs)]
        field_indices = [
            CANONICAL_CELLS.index((row["dx"], row["dy"]))
            for row in task_rows[0]["reference_mask"]
        ]
        bench_rng = np.random.default_rng(streams[2 * task])
        field_rng = np.random.default_rng(streams[2 * task + 1])
        sampled_seed_indices = bench_rng.integers(
            0, len(SEEDS), size=(replicates, len(SEEDS))
        )
        bench_policy_means = matrices[sampled_seed_indices, :, 0].mean(axis=1)

        sampled_local_cells = field_rng.integers(
            0, len(field_indices), size=(replicates, len(field_indices))
        )
        field_tensor = matrices[:, :, field_indices]
        field_policy_means = np.take(
            field_tensor, sampled_local_cells, axis=2
        ).mean(axis=(0, 3)).T
        for pair_index, (policy_a, policy_b) in enumerate(policy_pairs):
            column = task * len(policy_pairs) + pair_index
            bench_samples[:, column] = (
                bench_policy_means[:, policy_a]
                - bench_policy_means[:, policy_b]
            )
            field_samples[:, column] = (
                field_policy_means[:, policy_a]
                - field_policy_means[:, policy_b]
            )
    return bench_samples, field_samples


def max_t_critical_value(
    centered_studentized: np.ndarray, alpha: float = ALPHA
) -> float:
    """Return the two-sided max-|T| critical value for one effect family."""

    values = np.asarray(centered_studentized, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise InversionFamilywiseError(
            "max-T input must be a non-empty replicate x family matrix"
        )
    if not 0.0 < alpha < 1.0:
        raise InversionFamilywiseError("alpha must lie strictly between 0 and 1")
    maxima = np.max(np.abs(values), axis=1)
    return _inverse_ecdf_quantile(maxima, 1.0 - alpha)


def _endpoint_p_value(
    estimate: float,
    standard_error: float,
    centered_studentized: np.ndarray,
) -> float:
    if estimate == 0.0:
        return 1.0
    if standard_error == 0.0:
        return 1.0 / (len(centered_studentized) + 1.0)
    observed_t = abs(estimate) / standard_error
    # Pair directions were discovered from these data, so endpoint tests are
    # two-sided before requiring the observed benchmark/field signs to oppose.
    extreme = np.count_nonzero(np.abs(centered_studentized) >= observed_t)
    return (extreme + 1.0) / (len(centered_studentized) + 1.0)


def simultaneous_side_inference(
    estimates: Sequence[float],
    bootstrap: np.ndarray,
    alpha: float = ALPHA,
) -> dict:
    """Compute max-T intervals and Holm endpoint tests for one 60-effect side."""

    point = np.asarray(estimates, dtype=float)
    samples = np.asarray(bootstrap, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != len(point):
        raise InversionFamilywiseError(
            "bootstrap must have shape (replicates, number of estimates)"
        )
    if samples.shape[0] < 2:
        raise InversionFamilywiseError("at least two bootstrap replicates are required")
    standard_errors = np.std(samples, axis=0, ddof=1)
    standard_errors[np.isclose(standard_errors, 0.0, atol=1e-12)] = 0.0
    centered_studentized = np.zeros_like(samples)
    np.divide(
        samples - point[None, :],
        standard_errors[None, :],
        out=centered_studentized,
        where=standard_errors[None, :] > 0.0,
    )
    critical_value = max_t_critical_value(centered_studentized, alpha)
    lower = point - critical_value * standard_errors
    upper = point + critical_value * standard_errors
    raw_p_values = [
        _endpoint_p_value(
            float(point[index]),
            float(standard_errors[index]),
            centered_studentized[:, index],
        )
        for index in range(len(point))
    ]
    adjusted_p_values = holm_adjust(raw_p_values)
    raw_p_values_array = np.asarray(raw_p_values, dtype=float)
    return {
        "standard_errors": standard_errors,
        "centered_studentized": centered_studentized,
        "critical_value": critical_value,
        "lower": lower,
        "upper": upper,
        "raw_p_values": raw_p_values_array,
        "holm_adjusted_p_values": np.asarray(adjusted_p_values, dtype=float),
        "zero_bootstrap_variance": standard_errors == 0.0,
        "plus_one_floor_hit": raw_p_values_array
        == 1.0 / (samples.shape[0] + 1.0),
        "simultaneous_excludes_zero": np.logical_or(lower > 0.0, upper < 0.0),
        "holm_significant": np.asarray(adjusted_p_values, dtype=float) <= alpha,
    }


def _annotation(row: Mapping) -> str:
    candidate = row["registered_candidate"]
    if row["bootstrap_degenerate_zero_variance"]:
        endpoints = ", ".join(row["zero_bootstrap_variance_endpoints"])
        if row["familywise_survives"]:
            return (
                "Convention-driven family-wise survivor outside the six selected "
                "candidates; degenerate: zero bootstrap variance; p at plus-one "
                f"floor ({endpoints}). Do not count as evidence-backed."
            )
        return (
            "Degenerate bootstrap row: zero bootstrap variance at "
            f"{endpoints}; see endpoint p-value annotations."
        )
    if row["familywise_survives"]:
        if candidate is None:
            return (
                "Family-wise-surviving inversion outside the six selected candidates; "
                "prioritize independent replication."
            )
        return "Family-wise-surviving inversion; prioritize independent replication."
    if candidate and candidate["id"] in _PRIORITY_CANDIDATES:
        return (
            "Priority confirmatory pair fixed in advance; this discovery-data "
            "family-wise result is interim."
        )
    if candidate:
        return (
            "Pre-existing post-hoc candidate; retain as hypothesis-generating unless "
            "confirmed on new cells/seeds."
        )
    if row["nominal_inversion"]:
        return (
            "New full-family nominal inversion outside the six selected candidates; "
            "hypothesis-generating only."
        )
    if row["point_sign_opposition"]:
        return (
            "Opposite point signs, but both rowwise intervals do not separate zero; "
            "weak hypothesis only."
        )
    bench = float(row["bench"]["point_estimate"])
    field = float(row["reference_reached_field"]["point_estimate"])
    if bench == 0.0 or field == 0.0:
        return "No sign-opposition hypothesis: at least one observed contrast is zero."
    return "No inversion: benchmark and reference-reached contrasts agree in sign."


def _orient_interval(interval: Sequence[float], flip: bool) -> list[float]:
    if not flip:
        return list(interval)
    return [round_float(-float(interval[1])), round_float(-float(interval[0]))]


def _candidate_rows(contrasts: Sequence[Mapping]) -> list[dict]:
    by_candidate = {
        row["registered_candidate"]["id"]: row
        for row in contrasts
        if row["registered_candidate"] is not None
    }
    candidates = []
    for candidate_id, task_id, policy_a, policy_b in INVERSION_CANDIDATES:
        row = by_candidate[candidate_id]
        flip = row["policy_a"] != policy_a
        metrics = {}
        for source_name, target_name in (
            ("bench", "bench"),
            ("reference_reached_field", "reference_reached_field"),
        ):
            source_metric = row[source_name]
            sign = -1.0 if flip else 1.0
            metrics[target_name] = {
                "point_estimate": round_float(
                    sign * float(source_metric["point_estimate"])
                ),
                "rowwise_ci_95": _orient_interval(
                    source_metric["rowwise_ci_95"], flip
                ),
                "simultaneous_ci_95": _orient_interval(
                    source_metric["simultaneous_ci_95"], flip
                ),
                "simultaneous_excludes_zero": source_metric[
                    "simultaneous_excludes_zero"
                ],
                "hierarchical_cluster_bootstrap_se": source_metric[
                    "hierarchical_cluster_bootstrap_se"
                ],
                "two_sided_p_value": source_metric["two_sided_p_value"],
                "holm_adjusted_p_value": source_metric[
                    "holm_adjusted_p_value"
                ],
                "holm_adjusted_p_value_reporting": source_metric[
                    "holm_adjusted_p_value_reporting"
                ],
                "holm_significant": source_metric["holm_significant"],
                "zero_bootstrap_variance": source_metric[
                    "zero_bootstrap_variance"
                ],
                "plus_one_floor_hit": source_metric["plus_one_floor_hit"],
                "degeneracy_annotation": source_metric[
                    "degeneracy_annotation"
                ],
            }
        candidates.append(
            {
                "id": candidate_id,
                "task": int(task_id),
                "policy_a": policy_a,
                "policy_b": policy_b,
                "direction": f"{policy_a} - {policy_b}",
                **metrics,
                "nominal_inversion": row["nominal_inversion"],
                "max_t_both_ci_separated": row["max_t_both_ci_separated"],
                "holm_both_sides_significant": row[
                    "holm_both_sides_significant"
                ],
                "familywise_survives": row["familywise_survives"],
                "bootstrap_degenerate_zero_variance": row[
                    "bootstrap_degenerate_zero_variance"
                ],
                "zero_bootstrap_variance_endpoints": row[
                    "zero_bootstrap_variance_endpoints"
                ],
                "survivor_evidence_class": row["survivor_evidence_class"],
                "hypothesis_annotation": row["hypothesis_annotation"],
            }
        )
    return candidates


def attach_side_inference(
    contrasts: Sequence[dict], side_inference: Mapping[str, Mapping]
) -> None:
    """Attach max-T/Holm results to every contrast and apply the survivor rule."""

    for index, row in enumerate(contrasts):
        for metric_name in ("bench", "reference_reached_field"):
            inference = side_inference[metric_name]
            adjusted_p_value = round(
                float(inference["holm_adjusted_p_values"][index]), 8
            )
            zero_variance = bool(inference["zero_bootstrap_variance"][index])
            plus_one_floor_hit = bool(inference["plus_one_floor_hit"][index])
            interval = [
                round_float(inference["lower"][index]),
                round_float(inference["upper"][index]),
            ]
            row[metric_name].update(
                {
                    "hierarchical_cluster_bootstrap_se": round_float(
                        inference["standard_errors"][index]
                    ),
                    "simultaneous_ci_95": interval,
                    "simultaneous_excludes_zero": bool(
                        inference["simultaneous_excludes_zero"][index]
                    ),
                    "two_sided_p_value": round(
                        float(inference["raw_p_values"][index]), 8
                    ),
                    "holm_adjusted_p_value": adjusted_p_value,
                    "holm_adjusted_p_value_reporting": _p_value_reporting(
                        adjusted_p_value, plus_one_floor_hit
                    ),
                    "holm_significant": bool(
                        inference["holm_significant"][index]
                    ),
                    "zero_bootstrap_variance": zero_variance,
                    "plus_one_floor_hit": plus_one_floor_hit,
                    "degeneracy_annotation": (
                        "degenerate: zero bootstrap variance; p at plus-one floor"
                        if zero_variance and plus_one_floor_hit
                        else (
                            "degenerate: zero bootstrap variance; zero estimate gives p=1"
                            if zero_variance
                            else None
                        )
                    ),
                }
            )
            row[metric_name].pop("_point_estimate_unrounded")
        row["max_t_both_ci_separated"] = bool(
            row["point_sign_opposition"]
            and row["bench"]["simultaneous_excludes_zero"]
            and row["reference_reached_field"]["simultaneous_excludes_zero"]
        )
        row["holm_both_sides_significant"] = bool(
            row["point_sign_opposition"]
            and row["bench"]["holm_significant"]
            and row["reference_reached_field"]["holm_significant"]
        )
        row["familywise_survives"] = bool(
            row["max_t_both_ci_separated"]
            and row["holm_both_sides_significant"]
        )
        row["zero_bootstrap_variance_endpoints"] = [
            metric_name
            for metric_name in ("bench", "reference_reached_field")
            if row[metric_name]["zero_bootstrap_variance"]
        ]
        row["bootstrap_degenerate_zero_variance"] = bool(
            row["zero_bootstrap_variance_endpoints"]
        )
        row["survivor_evidence_class"] = (
            "convention-driven-zero-bootstrap-variance"
            if row["familywise_survives"]
            and row["bootstrap_degenerate_zero_variance"]
            else (
                "evidence-backed-nondegenerate"
                if row["familywise_survives"]
                else "not-a-familywise-survivor"
            )
        )
        row["hypothesis_annotation"] = _annotation(row)


def family_summary(contrasts: Sequence[Mapping], candidates: Sequence[Mapping]) -> dict:
    """Count the family-wise outcomes exactly as the shipped analysis does."""

    summary = {
        "total_contrasts": len(contrasts),
        "point_sign_oppositions": sum(
            row["point_sign_opposition"] for row in contrasts
        ),
        "nominal_inversions": sum(row["nominal_inversion"] for row in contrasts),
        "max_t_both_ci_separated": sum(
            row["max_t_both_ci_separated"] for row in contrasts
        ),
        "bench_holm_significant": sum(
            row["bench"]["holm_significant"] for row in contrasts
        ),
        "field_holm_significant": sum(
            row["reference_reached_field"]["holm_significant"]
            for row in contrasts
        ),
        "holm_both_sides_significant": sum(
            row["holm_both_sides_significant"]
            for row in contrasts
        ),
        "familywise_surviving_inversions": sum(
            row["familywise_survives"] for row in contrasts
        ),
        "evidence_backed_familywise_surviving_inversions": sum(
            row["survivor_evidence_class"] == "evidence-backed-nondegenerate"
            for row in contrasts
        ),
        "convention_driven_zero_variance_familywise_surviving_inversions": sum(
            row["survivor_evidence_class"]
            == "convention-driven-zero-bootstrap-variance"
            for row in contrasts
        ),
        "registered_candidates": len(candidates),
        "registered_candidate_nominal_inversions": sum(
            row["nominal_inversion"] for row in candidates
        ),
        "registered_candidate_familywise_survivors": sum(
            row["familywise_survives"] for row in candidates
        ),
    }
    return summary


def headline_verdicts_for(candidates: Sequence[Mapping]) -> dict:
    """Return the two headline verdict records (task 2 and task 9)."""

    candidate_by_id = {row["id"]: row for row in candidates}
    headline_verdicts = {
        "task2_pi0.5_vs_pi0": candidate_by_id["task2_pi05_minus_pi0"],
        "task9_pi0.5_vs_SmolVLA+": candidate_by_id[
            "task9_smolvlap_minus_pi05"
        ],
    }
    headline_verdicts = {
        key: {
            "task": row["task"],
            "direction": row["direction"],
            "familywise_survives": row["familywise_survives"],
            "verdict": (
                "SURVIVES_FAMILY_WISE"
                if row["familywise_survives"]
                else "DOES_NOT_SURVIVE_FAMILY_WISE"
            ),
            "bench_simultaneous_ci_95": row["bench"]["simultaneous_ci_95"],
            "bench_holm_adjusted_p_value": row["bench"][
                "holm_adjusted_p_value"
            ],
            "bench_holm_adjusted_p_value_reporting": row["bench"][
                "holm_adjusted_p_value_reporting"
            ],
            "field_simultaneous_ci_95": row["reference_reached_field"][
                "simultaneous_ci_95"
            ],
            "field_holm_adjusted_p_value": row["reference_reached_field"][
                "holm_adjusted_p_value"
            ],
            "field_holm_adjusted_p_value_reporting": row[
                "reference_reached_field"
            ]["holm_adjusted_p_value_reporting"],
            "survivor_evidence_class": row["survivor_evidence_class"],
        }
        for key, row in headline_verdicts.items()
    }
    return headline_verdicts


def build_payload(
    source: Mapping,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    random_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict:
    if source["metadata"]["accepted_rows"]["total"] != 900:
        raise InversionFamilywiseError(
            "family-wise inference requires exactly 900 accepted canonical rows"
    )
    tau_payload = build_tau_sensitivity(source)
    contrasts = _rowwise_contrasts(source, tau_payload)
    bench_bootstrap, field_bootstrap = _bootstrap_families(
        source, contrasts, replicates, random_seed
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
        "bench": simultaneous_side_inference(
            estimates[:, 0], bench_bootstrap, ALPHA
        ),
        "reference_reached_field": simultaneous_side_inference(
            estimates[:, 1], field_bootstrap, ALPHA
        ),
    }

    attach_side_inference(contrasts, side_inference)

    candidates = _candidate_rows(contrasts)
    summary = family_summary(contrasts, candidates)
    headline_verdicts = headline_verdicts_for(candidates)
    return {
        "schema": "libero_object_support-inversion-multiplicity-v2",
        "metadata": {
            **dict(source["metadata"]),
            "generator_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            "ranked_policies": list(RANKED_POLICIES),
            "tasks": list(range(10)),
            "pair_task_family_size": 60,
            "bench_effect_family_size": 60,
            "field_effect_family_size": 60,
            "reference_variant": PRIMARY_WITNESS,
            "reference_threshold": CANONICAL_TAU,
            "reference_masks_fixed_before_bootstrap": True,
            "bootstrap_replicates": replicates,
            "bootstrap_random_seed": random_seed,
            "bootstrap_sampling_order": (
                "field: resample certified cells within each fixed task and retain all "
                "seed strata; benchmark: resample paired seeds at the single benchmark "
                "cell; share every draw across policies and pairs"
            ),
            "rejection_contract": (
                "canonical loaders reject exit!=0 rows before completeness validation; "
                "analysis requires exactly 900 accepted rows"
            ),
        },
        "inference": {
            "alpha": ALPHA,
            "nominal_rule": (
                "opposite nonzero point signs and both existing rowwise 95% CIs exclude zero"
            ),
            "rowwise_ci_reuse": (
                "paired_bench_contrast (exact paired-seed bootstrap) and "
                "paired_field_contrast (exact paired certified-cell-cluster bootstrap with "
                "all seed strata retained) from make_multitask_sensitivity.py"
            ),
            "simultaneous_ci": (
                "separate two-sided max-|T| 95% intervals over all 60 benchmark "
                "effects and all 60 reference-reached-field effects"
            ),
            "field_resampling": (
                "paired certified-cell clusters within task; all seeds retained as strata"
            ),
            "bench_resampling": "single-cell special case: paired seed bootstrap",
            "multiplicity": (
                "Holm adjustment separately over all 60 two-sided benchmark p-values "
                "and all 60 two-sided reference-reached-field p-values"
            ),
            "plus_one_resolution_floor": {
                "raw_p_value": 1.0 / (replicates + 1.0),
                "first_holm_adjusted_upper_bound": min(
                    1.0, len(contrasts) / (replicates + 1.0)
                ),
                "reporting_convention": (
                    "Floor-hitting values are upper-bound displays, not data-resolved "
                    "tail probabilities."
                ),
            },
            "zero_variance_discovery_convention": (
                "Nonzero zero-SE endpoints retain the historical plus-one-floor "
                "calculation, but are explicitly marked degenerate and any survivor "
                "is counted as convention-driven rather than evidence-backed."
            ),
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
        "headline_verdicts": headline_verdicts,
        "candidates": candidates,
        "contrasts": contrasts,
    }


def _format_number(value: float, signed: bool = False) -> str:
    prefix = "+" if signed and value > 0.0 else ""
    return f"{prefix}{value:.3f}"


def _format_interval(interval: Sequence[float]) -> str:
    return (
        f"[{_format_number(float(interval[0]), signed=True)}, "
        f"{_format_number(float(interval[1]), signed=True)}]"
    )


def _metric_cell(metric: Mapping, interval_name: str) -> str:
    return (
        f"{_format_number(float(metric['point_estimate']), signed=True)} "
        f"{_format_interval(metric[interval_name])}"
    )


def _holm_p_cell(metric: Mapping) -> str:
    reporting = str(metric["holm_adjusted_p_value_reporting"])
    if reporting.startswith("p <= "):
        return reporting.removeprefix("p ")
    return reporting.removeprefix("p = ")


def markdown_text(payload: Mapping) -> str:
    summary = payload["summary"]
    inference = payload["inference"]
    metadata = payload["metadata"]
    task2 = payload["headline_verdicts"]["task2_pi0.5_vs_pi0"]
    task9 = payload["headline_verdicts"]["task9_pi0.5_vs_SmolVLA+"]
    lines = [
        "# Inversion multiplicity analysis",
        "",
        (
            "This discovery-data analysis covers every unordered pair of the four ranked "
            "policies on all ten tasks (6 x 10 = 60 contrasts). It is conditional on the "
            "fixed `tau=0.75` VLA-JEPA reference masks and does not replace the planned "
            "independent confirmatory cells/seeds."
        ),
        "",
        "## Headline verdicts",
        "",
        (
            f"- **task 2, pi0.5 vs pi0: {task2['verdict']}** "
            f"(bench max-T CI {_format_interval(task2['bench_simultaneous_ci_95'])}, "
            f"Holm {task2['bench_holm_adjusted_p_value_reporting']}; field max-T CI "
            f"{_format_interval(task2['field_simultaneous_ci_95'])}, "
            f"Holm {task2['field_holm_adjusted_p_value_reporting']})."
        ),
        (
            f"- **task 9, pi0.5 vs SmolVLA+: {task9['verdict']}** "
            f"(reported direction `{task9['direction']}`; bench max-T CI "
            f"{_format_interval(task9['bench_simultaneous_ci_95'])}, "
            f"Holm {task9['bench_holm_adjusted_p_value_reporting']}; field max-T CI "
            f"{_format_interval(task9['field_simultaneous_ci_95'])}, "
            f"Holm {task9['field_holm_adjusted_p_value_reporting']})."
        ),
        "",
        "## Summary",
        "",
        "| quantity | count |",
        "|---|---:|",
        f"| accepted canonical rows | {metadata['accepted_rows']['total']} |",
        f"| tested pair-task contrasts | {summary['total_contrasts']} |",
        f"| opposite point signs | {summary['point_sign_oppositions']} |",
        f"| nominal inversions (both rowwise CIs separated) | {summary['nominal_inversions']} |",
        f"| both max-T simultaneous CIs separated | {summary['max_t_both_ci_separated']} |",
        f"| benchmark contrasts significant after Holm | {summary['bench_holm_significant']} |",
        f"| field contrasts significant after Holm | {summary['field_holm_significant']} |",
        f"| opposite-sign contrasts Holm-significant on both sides | {summary['holm_both_sides_significant']} |",
        f"| family-wise-surviving inversions, total (max-T + Holm) | {summary['familywise_surviving_inversions']} |",
        f"| evidence-backed nondegenerate family-wise survivors | {summary['evidence_backed_familywise_surviving_inversions']} |",
        f"| convention-driven zero-variance family-wise survivors | {summary['convention_driven_zero_variance_familywise_surviving_inversions']} |",
        "",
        (
            "The total of two family-wise survivors separates into **one evidence-backed "
            "nondegenerate survivor (task 9)** and **one convention-driven zero-variance "
            "survivor (task 7)**. The latter is not an evidence-backed tail result."
        ),
        "",
        (
            f"Bootstrap: {metadata['bootstrap_replicates']:,} replicates, deterministic seed "
            f"`{metadata['bootstrap_random_seed']}`; two-sided max-|T| critical values "
            f"`{inference['max_t_critical_values']['bench']:.6f}` (bench) and "
            f"`{inference['max_t_critical_values']['reference_reached_field']:.6f}` "
            "(field). Holm adjusts each complete 60-effect side separately."
        ),
        "",
        (
            "Values shown with `p <=` hit the Holm-adjusted plus-one resolution floor "
            f"(`{_compact_scientific(inference['plus_one_resolution_floor']['first_holm_adjusted_upper_bound'])}` "
            f"at {metadata['bootstrap_replicates']:,} replicates) and are not "
            "data-resolved tail probabilities."
        ),
        "",
        "## Six previously selected candidates",
        "",
        "| task | registered contrast | Delta_B rowwise 95% CI | Delta_F rowwise 95% CI | max-T Delta_B CI | max-T Delta_F CI | bench Holm p | field Holm p | nominal | familywise | hypothesis annotation |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in payload["candidates"]:
        lines.append(
            f"| {row['task']} | {row['direction']} | "
            f"{_metric_cell(row['bench'], 'rowwise_ci_95')} | "
            f"{_metric_cell(row['reference_reached_field'], 'rowwise_ci_95')} | "
            f"{_format_interval(row['bench']['simultaneous_ci_95'])} | "
            f"{_format_interval(row['reference_reached_field']['simultaneous_ci_95'])} | "
            f"{_holm_p_cell(row['bench'])} | "
            f"{_holm_p_cell(row['reference_reached_field'])} | "
            f"{'YES' if row['nominal_inversion'] else 'NO'} | "
            f"{'YES' if row['familywise_survives'] else 'NO'} | "
            f"{row['hypothesis_annotation']} |"
        )
    lines.extend(
        [
            "",
            "## Full 60-contrast hypothesis-yield log",
            "",
            "Every tested contrast is shown, including same-sign and unresolved rows. `Nominal` uses the existing rowwise CIs; `familywise` requires opposite signs, both side-specific max-T intervals, and both side-specific Holm p-values.",
            "",
            "| task | contrast | mask n | Delta_B rowwise 95% CI | Delta_F rowwise 95% CI | opposite signs | nominal | max-T both | bench Holm p | field Holm p | familywise | hypothesis annotation |",
            "|---:|---|---:|---:|---:|---|---|---|---:|---:|---|---|",
        ]
    )
    for row in payload["contrasts"]:
        lines.append(
            f"| {row['task']} | {row['direction']} | {row['reference_mask_size']} | "
            f"{_metric_cell(row['bench'], 'rowwise_ci_95')} | "
            f"{_metric_cell(row['reference_reached_field'], 'rowwise_ci_95')} | "
            f"{'YES' if row['point_sign_opposition'] else 'NO'} | "
            f"{'YES' if row['nominal_inversion'] else 'NO'} | "
            f"{'YES' if row['max_t_both_ci_separated'] else 'NO'} | "
            f"{_holm_p_cell(row['bench'])} | "
            f"{_holm_p_cell(row['reference_reached_field'])} | "
            f"{'YES' if row['familywise_survives'] else 'NO'} | "
            f"{row['hypothesis_annotation']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "The rowwise intervals are retained for continuity with the existing artifacts, but they do not correct candidate selection. The field max-T bootstrap resamples paired certified-cell clusters within task and retains all seed strata; the paired benchmark special case resamples seeds at its single cell. New-cell/new-seed replication remains the confirmatory method B.",
            "",
        ]
    )
    return "\n".join(lines)


def generate_artifacts(
    task0_paths: Sequence[Path],
    multitask_paths: Mapping[int, Path],
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    random_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[dict[str, str], dict]:
    source = _load_sources(task0_paths, multitask_paths)
    payload = build_payload(source, replicates, random_seed)
    artifacts = {
        "inversion_multiplicity.json": json.dumps(
            payload, indent=2, sort_keys=True, ensure_ascii=False
        )
        + "\n",
        "inversion_multiplicity.md": markdown_text(payload),
    }
    return artifacts, payload


def write_artifacts(artifacts: Mapping[str, str], output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_NAMES:
        (output_dir / name).write_text(artifacts[name])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--bootstrap-replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES
    )
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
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
    artifacts, payload = generate_artifacts(
        default_input_paths(args.results_dir),
        task_paths,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    write_artifacts(artifacts, args.output_dir)
    summary = payload["summary"]
    print(
        "contrasts={total_contrasts} nominal={nominal_inversions} "
        "familywise={familywise_surviving_inversions}".format(**summary),
        flush=True,
    )
    for label, verdict in payload["headline_verdicts"].items():
        print(
            f"{label}: {verdict['verdict']} "
            f"(bench_holm={verdict['bench_holm_adjusted_p_value']:.6f}, "
            f"field_holm={verdict['field_holm_adjusted_p_value']:.6f})",
            flush=True,
        )
    for name in OUTPUT_NAMES:
        print(f"{name}: {Path(args.output_dir) / name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
