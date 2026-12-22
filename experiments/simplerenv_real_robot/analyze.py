#!/usr/bin/env python3
"""Compare the simulated orderings with the published real-robot ordering.

Inputs: the episode list (``analysis_spec``), the parsed per-episode records
(``parse_results.py``) and the reference-selected cells
(``select_conditions.py``). For each of the five checkpoints the script forms
the standard score (upright episodes at the 25 official placements), the B0
score (the six base placements of the translation cells) and the
reference-selected score (the field episodes at the reference-selected cells,
averaged per cell), and compares each simulated ordering with the published
real-robot success rates by Kendall's tau-b and by MMRV, with a bootstrap over
placements (seeded, fixed number of draws) and a Beta posterior over the
real-robot counts. It writes the full analysis as JSON and prints a summary.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from common import ContractError, atomic_write_json, load_json_strict, sha256_bytes
from episodes import EPISODE_LIST_PATH, load_episode_list


def mmrv(
    perf_sim: Sequence[float],
    perf_real: Sequence[float],
    relation: str,
) -> dict[str, Any]:
    """Both literal MMRV forms with real-performance violation weights."""

    sim = np.asarray(perf_sim, dtype=np.float64)
    real = np.asarray(perf_real, dtype=np.float64)
    if sim.ndim != 1 or real.shape != sim.shape or len(sim) < 2:
        raise ValueError("MMRV expects equal one-dimensional vectors")
    if not np.all(np.isfinite(sim)) or not np.all(np.isfinite(real)):
        raise ValueError("MMRV inputs must be finite")
    if relation not in {"gt", "lt"}:
        raise ValueError("MMRV relation must be 'gt' or 'lt'")
    compare = np.greater if relation == "gt" else np.less
    contributions = np.zeros(len(sim), dtype=np.float64)
    for i in range(len(sim)):
        violations = []
        for j in range(len(sim)):
            if bool(compare(sim[i], sim[j])) != bool(compare(real[i], real[j])):
                violations.append(abs(float(real[i] - real[j])))
        contributions[i] = max(violations, default=0.0)
    tied_sim = sum(
        sim[i] == sim[j]
        for i, j in itertools.combinations(range(len(sim)), 2)
    )
    tied_real = sum(
        real[i] == real[j]
        for i, j in itertools.combinations(range(len(real)), 2)
    )
    return {
        "value": float(np.mean(contributions)),
        "per_policy_contributions": contributions.tolist(),
        "tied_pair_count_sim": int(tied_sim),
        "tied_pair_count_real": int(tied_real),
        "distinct_sim_score_levels": int(len(np.unique(sim))),
        "distinct_real_score_levels": int(len(np.unique(real))),
    }


def mmrv_batch(
    perf_sim: np.ndarray,
    perf_real: np.ndarray,
    relation: str,
) -> np.ndarray:
    """Vectorized MMRV; first dimension indexes Monte Carlo replicates."""

    sim = np.asarray(perf_sim, dtype=np.float64)
    real = np.asarray(perf_real, dtype=np.float64)
    if sim.ndim == 1:
        sim = sim[None, :]
    if real.ndim == 1:
        real = real[None, :]
    sim, real = np.broadcast_arrays(sim, real)
    if sim.ndim != 2 or sim.shape[1] < 2:
        raise ValueError("batch MMRV expects [replicate,policy] arrays")
    if relation == "gt":
        compare = np.greater
    elif relation == "lt":
        compare = np.less
    else:
        raise ValueError("MMRV relation must be 'gt' or 'lt'")
    per_policy = np.zeros_like(sim)
    for i in range(sim.shape[1]):
        maximum = np.zeros(sim.shape[0], dtype=np.float64)
        for j in range(sim.shape[1]):
            mismatch = compare(sim[:, i], sim[:, j]) != compare(
                real[:, i], real[:, j]
            )
            weight = np.abs(real[:, i] - real[:, j])
            maximum = np.maximum(maximum, np.where(mismatch, weight, 0.0))
        per_policy[:, i] = maximum
    return np.mean(per_policy, axis=1)


def kendall_tau_b(
    first: Sequence[float], second: Sequence[float]
) -> float:
    values = kendall_tau_b_batch(
        np.asarray(first, dtype=np.float64)[None, :],
        np.asarray(second, dtype=np.float64)[None, :],
    )
    return float(values[0])


def kendall_tau_b_batch(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if y.ndim == 1:
        y = y[None, :]
    x, y = np.broadcast_arrays(x, y)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("Kendall tau-b expects [replicate,policy] arrays")
    concordant = np.zeros(x.shape[0], dtype=np.float64)
    discordant = np.zeros(x.shape[0], dtype=np.float64)
    ties_x = np.zeros(x.shape[0], dtype=np.float64)
    ties_y = np.zeros(x.shape[0], dtype=np.float64)
    for i, j in itertools.combinations(range(x.shape[1]), 2):
        sign_x = np.sign(x[:, i] - x[:, j])
        sign_y = np.sign(y[:, i] - y[:, j])
        product = sign_x * sign_y
        concordant += product > 0
        discordant += product < 0
        ties_x += (sign_x == 0) & (sign_y != 0)
        ties_y += (sign_x != 0) & (sign_y == 0)
    numerator = concordant - discordant
    denominator = np.sqrt(
        (concordant + discordant + ties_x)
        * (concordant + discordant + ties_y)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def named_rng(seed: int, name: str) -> np.random.Generator:
    digest = bytes.fromhex(sha256_bytes(name.encode("utf-8")))
    words = np.frombuffer(digest[:16], dtype="<u4").astype(np.uint32)
    sequence = np.random.SeedSequence([int(seed), *(int(word) for word in words)])
    return np.random.default_rng(sequence)


def bootstrap_indices(
    *,
    n_replicates: int,
    n_standard_points: int,
    n_b0_points: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if n_replicates <= 0:
        raise ValueError("n_replicates must be positive")
    standard = named_rng(seed, "S_std.point_indices").integers(
        0,
        n_standard_points,
        size=(n_replicates, n_standard_points),
        dtype=np.int16,
    )
    # This exact array is consumed by both S_B0 and every S_field variant.
    b0_shared = named_rng(seed, "S_B0_S_field.shared_b0_indices").integers(
        0,
        n_b0_points,
        size=(n_replicates, n_b0_points),
        dtype=np.int8,
    )
    return standard, b0_shared


def _point_matrix_bootstrap(
    point_matrix: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    matrix = np.asarray(point_matrix, dtype=np.float64)
    return np.stack(
        [matrix[policy_index][indices].mean(axis=1) for policy_index in range(len(matrix))],
        axis=1,
    )


def _field_tensor_bootstrap(
    field_tensor: np.ndarray, b0_indices: np.ndarray
) -> np.ndarray:
    tensor = np.asarray(field_tensor, dtype=np.float64)
    if tensor.shape[1] == 0:
        return np.full((len(b0_indices), tensor.shape[0]), np.nan)
    policy_draws = []
    for policy_index in range(tensor.shape[0]):
        selected = tensor[policy_index][:, b0_indices]
        policy_draws.append(selected.mean(axis=(0, 2)))
    return np.stack(policy_draws, axis=1)


def beta_draws(
    real_counts: Mapping[str, Sequence[int]],
    policy_ids: Sequence[str],
    *,
    n_replicates: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    draws = []
    means = []
    for policy_id in policy_ids:
        successes, trials = (int(value) for value in real_counts[policy_id])
        if not 0 <= successes <= trials or trials <= 0:
            raise ContractError(f"invalid real count for {policy_id}")
        draws.append(
            rng.beta(
                successes + 0.5,
                trials - successes + 0.5,
                size=n_replicates,
            )
        )
        means.append((successes + 0.5) / (trials + 1.0))
    return np.stack(draws, axis=1), np.asarray(means, dtype=np.float64)


def observed_real_rates(
    real_counts: Mapping[str, Sequence[int]],
    policy_ids: Sequence[str],
) -> np.ndarray:
    """Return the literal standing-real k/N vector used for point estimates."""

    rates = []
    for policy_id in policy_ids:
        successes, trials = (int(value) for value in real_counts[policy_id])
        if not 0 <= successes <= trials or trials <= 0:
            raise ContractError(f"invalid real count for {policy_id}")
        rates.append(successes / trials)
    return np.asarray(rates, dtype=np.float64)


def plus_one_probability(mask: np.ndarray) -> dict[str, float | int]:
    indicator = np.asarray(mask, dtype=bool)
    successes = int(np.count_nonzero(indicator))
    trials = int(indicator.size)
    probability = (1.0 + successes) / (trials + 1.0)
    standard_error = math.sqrt(probability * (1.0 - probability) / trials)
    return {
        "strict_successes": successes,
        "replicates": trials,
        "probability_plus_one": probability,
        "mc_standard_error": standard_error,
    }


def _distribution_summary(values: np.ndarray) -> dict[str, float | None]:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        return {
            "mean": None,
            "q025": None,
            "q500": None,
            "q975": None,
        }
    return {
        "mean": float(np.mean(array)),
        "q025": float(np.quantile(array, 0.025)),
        "q500": float(np.quantile(array, 0.5)),
        "q975": float(np.quantile(array, 0.975)),
    }


def _finite_or_none(value: float) -> float | None:
    result = float(value)
    return result if math.isfinite(result) else None


def _sign_or_zero(value: Any) -> int:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return 0
    return int(np.sign(float(value)))


def kendall_joint_uncertainty_sensitivity(
    joint_delta_tau: np.ndarray,
    exact_vector_g_tau: float | None,
) -> dict[str, Any]:
    """Summarize the joint-uncertainty distribution of the Kendall difference."""

    values = np.asarray(joint_delta_tau, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("joint Delta_tau must be a non-empty vector")
    if not np.all(np.isfinite(values)) or exact_vector_g_tau is None:
        return {
            "gating": False,
            "mean": None,
            "mc_standard_error_of_mean": None,
            "P_star_Delta_tau_gt_0": None,
            "sign_stability": None,
            "exact_vector_g_tau": exact_vector_g_tau,
            "joint_mean_sign": None,
            "exact_vector_sign": _sign_or_zero(exact_vector_g_tau),
            "disagreement_with_exact_vector_g_tau": None,
            "disclosure": "UNDEFINED JOINT KENDALL SENSITIVITY",
        }
    mean = float(np.mean(values))
    mc_se = (
        float(np.std(values, ddof=1) / math.sqrt(values.size))
        if values.size > 1
        else 0.0
    )
    exact_sign = _sign_or_zero(exact_vector_g_tau)
    joint_sign = _sign_or_zero(mean)
    replicate_signs = np.sign(values).astype(np.int8)
    sign_match = replicate_signs == exact_sign
    disagreement = joint_sign != exact_sign
    return {
        "gating": False,
        "mean": mean,
        "mc_standard_error_of_mean": mc_se,
        "P_star_Delta_tau_gt_0": plus_one_probability(values > 0),
        "sign_stability": {
            "definition": (
                "plus-one support that each joint-replicate sign equals "
                "the exact-vector g_tau sign"
            ),
            "support_same_sign_as_exact_vector_g_tau": (
                plus_one_probability(sign_match)
            ),
            "replicate_sign_counts": {
                "negative": int(np.count_nonzero(replicate_signs < 0)),
                "zero": int(np.count_nonzero(replicate_signs == 0)),
                "positive": int(np.count_nonzero(replicate_signs > 0)),
            },
        },
        "exact_vector_g_tau": float(exact_vector_g_tau),
        "joint_mean_sign": joint_sign,
        "exact_vector_sign": exact_sign,
        "disagreement_with_exact_vector_g_tau": disagreement,
        "disclosure": (
            "JOINT-UNCERTAINTY DELTA_TAU SIGN DISAGREES WITH "
            "EXACT-VECTOR G_TAU"
            if disagreement
            else "JOINT-UNCERTAINTY DELTA_TAU SIGN AGREES WITH "
            "EXACT-VECTOR G_TAU"
        ),
    }


def compare_endpoints(
    *,
    baseline_name: str,
    baseline_exact: np.ndarray,
    field_exact: np.ndarray,
    baseline_bootstrap: np.ndarray,
    field_bootstrap: np.ndarray,
    real_draws: np.ndarray,
    real_point: np.ndarray,
    real_mean: np.ndarray,
) -> dict[str, Any]:
    baseline_exact = np.asarray(baseline_exact, dtype=np.float64)
    field_exact = np.asarray(field_exact, dtype=np.float64)
    point_metrics: dict[str, Any] = {}
    joint: dict[str, Any] = {}
    r_only: dict[str, Any] = {}
    sim_only: dict[str, Any] = {}

    for relation in ("gt", "lt"):
        baseline_point = mmrv(baseline_exact, real_point, relation)
        field_point = mmrv(field_exact, real_point, relation)
        delta_point = baseline_point["value"] - field_point["value"]
        point_metrics[f"M_{relation}"] = {
            "baseline": baseline_point,
            "field": field_point,
            "delta": delta_point,
        }

        joint_delta = mmrv_batch(
            baseline_bootstrap, real_draws, relation
        ) - mmrv_batch(field_bootstrap, real_draws, relation)
        joint[f"Delta_M_{relation}"] = {
            "summary": _distribution_summary(joint_delta),
            "support_positive": plus_one_probability(joint_delta > 0),
            "support_negative": plus_one_probability(joint_delta < 0),
        }
        r_delta = mmrv_batch(
            baseline_exact, real_draws, relation
        ) - mmrv_batch(field_exact, real_draws, relation)
        r_only[f"Delta_M_{relation}"] = {
            "summary": _distribution_summary(r_delta),
            "support_positive": plus_one_probability(r_delta > 0),
            "support_negative": plus_one_probability(r_delta < 0),
        }
        sim_delta = mmrv_batch(
            baseline_bootstrap, real_mean, relation
        ) - mmrv_batch(field_bootstrap, real_mean, relation)
        sim_only[f"Delta_M_{relation}"] = {
            "summary": _distribution_summary(sim_delta),
            "support_positive": plus_one_probability(sim_delta > 0),
            "support_negative": plus_one_probability(sim_delta < 0),
        }

    exact_tau_baseline = kendall_tau_b(baseline_exact, real_point)
    exact_tau_field = kendall_tau_b(field_exact, real_point)
    point_delta_tau = exact_tau_field - exact_tau_baseline
    joint_delta_tau = kendall_tau_b_batch(
        field_bootstrap, real_draws
    ) - kendall_tau_b_batch(baseline_bootstrap, real_draws)
    r_delta_tau = kendall_tau_b_batch(
        field_exact, real_draws
    ) - kendall_tau_b_batch(baseline_exact, real_draws)
    sim_delta_tau = kendall_tau_b_batch(
        field_bootstrap, real_mean
    ) - kendall_tau_b_batch(baseline_bootstrap, real_mean)
    tau_joint_defined = bool(np.all(np.isfinite(joint_delta_tau)))
    tau_r_defined = bool(np.all(np.isfinite(r_delta_tau)))
    tau_sim_defined = bool(np.all(np.isfinite(sim_delta_tau)))
    g_tau = float(np.mean(r_delta_tau)) if tau_r_defined else None
    joint_tau_sensitivity = kendall_joint_uncertainty_sensitivity(
        joint_delta_tau,
        g_tau,
    )
    q_gt = joint["Delta_M_gt"]["support_positive"]["probability_plus_one"]
    q_lt = joint["Delta_M_lt"]["support_positive"]["probability_plus_one"]
    return {
        "baseline": baseline_name,
        "field": "S_field_mask",
        "point": {
            **point_metrics,
            "tau_baseline": _finite_or_none(exact_tau_baseline),
            "tau_field": _finite_or_none(exact_tau_field),
            "Delta_tau": _finite_or_none(point_delta_tau),
        },
        "joint_posterior_bootstrap_support": {
            **joint,
            "Delta_tau": {
                "summary": _distribution_summary(joint_delta_tau),
                "support_positive": (
                    plus_one_probability(joint_delta_tau > 0)
                    if tau_joint_defined
                    else None
                ),
                "support_negative": (
                    plus_one_probability(joint_delta_tau < 0)
                    if tau_joint_defined
                    else None
                ),
            },
        },
        "R_only": {
            **r_only,
            "Delta_tau": (
                _distribution_summary(r_delta_tau) if tau_r_defined else None
            ),
        },
        "sim_only": {
            **sim_only,
            "Delta_tau": (
                _distribution_summary(sim_delta_tau) if tau_sim_defined else None
            ),
        },
        "q_M": min(float(q_gt), float(q_lt)),
        "g_tau": g_tau,
        "kendall_joint_uncertainty_sensitivity": (
            joint_tau_sensitivity
        ),
        "baseline_constant": bool(np.all(baseline_exact == baseline_exact[0])),
        "field_constant": bool(np.all(field_exact == field_exact[0])),
    }


def _records_by(
    records: Sequence[Mapping[str, Any]],
    **conditions: Any,
) -> list[Mapping[str, Any]]:
    return [
        record
        for record in records
        if all(record.get(key) == value for key, value in conditions.items())
    ]


def build_analysis_arrays(
    records: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    cells: Sequence[str],
) -> dict[str, Any]:
    policy_ids = list(spec["policy_ids"])
    point_ids = list(spec["official_point_ids"])
    b0_ids = list(spec["b0_point_ids"])
    urdf_ids = list(spec["urdf_ids"])
    standing = spec["standing_orientation"]
    seeds_by_policy = {
        key: list(value) for key, value in spec["policy_rng_seeds"].items()
    }

    standard = np.empty((len(policy_ids), len(point_ids)), dtype=np.float64)
    for policy_index, policy_id in enumerate(policy_ids):
        expected_per_point = len(urdf_ids) * len(seeds_by_policy[policy_id])
        for point_index, point_id in enumerate(point_ids):
            rows = [
                record
                for record in records
                if record["endpoint"] == spec["standard_endpoint"]
                and record["orientation"] == standing
                and record["policy_id"] == policy_id
                and record["base_point_id"] == point_id
            ]
            if len(rows) != expected_per_point:
                raise ContractError(
                    f"standard tensor incomplete for {policy_id}/{point_id}"
                )
            standard[policy_index, point_index] = np.mean(
                [int(record["success"]) for record in rows]
            )

    point_lookup = {point_id: index for index, point_id in enumerate(point_ids)}
    b0 = standard[:, [point_lookup[point_id] for point_id in b0_ids]]
    field = np.empty(
        (len(policy_ids), len(cells), len(b0_ids)),
        dtype=np.float64,
    )
    for policy_index, policy_id in enumerate(policy_ids):
        expected_per_point = len(urdf_ids) * len(seeds_by_policy[policy_id])
        for cell_index, cell_id in enumerate(cells):
            for point_index, point_id in enumerate(b0_ids):
                rows = [
                    record
                    for record in records
                    if record["endpoint"] == spec["field_endpoint"]
                    and record["policy_id"] == policy_id
                    and record["canonical_cell_id"] == cell_id
                    and record["base_point_id"] == point_id
                ]
                if len(rows) != expected_per_point:
                    raise ContractError(
                        f"field tensor incomplete for "
                        f"{policy_id}/{cell_id}/{point_id}"
                    )
                field[policy_index, cell_index, point_index] = np.mean(
                    [int(record["success"]) for record in rows]
                )
    return {
        "standard_points": standard,
        "b0_points": b0,
        "field_cell_points": field,
        "S_std": standard.mean(axis=1),
        "S_B0": b0.mean(axis=1),
        "S_field": (
            field.mean(axis=(1, 2))
            if len(cells)
            else np.full(len(policy_ids), np.nan)
        ),
        "cells": list(cells),
    }


def deduplicated_field(
    records: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    cells: Sequence[str],
    b0_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Equal-state point estimate plus B0-reweighting bootstrap."""

    policy_ids = list(spec["policy_ids"])
    b0_ids = list(spec["b0_point_ids"])
    b0_lookup = {point_id: index for index, point_id in enumerate(b0_ids)}
    exact = np.empty(len(policy_ids), dtype=np.float64)
    boot = np.empty((len(b0_indices), len(policy_ids)), dtype=np.float64)
    group_counts: dict[str, int] = {}
    sampled_counts = np.stack(
        [(b0_indices == index).sum(axis=1) for index in range(len(b0_ids))],
        axis=1,
    ).astype(np.float64)

    for policy_index, policy_id in enumerate(policy_ids):
        rows = [
            record
            for record in records
            if record["endpoint"] == spec["field_endpoint"]
            and record["policy_id"] == policy_id
            and record["canonical_cell_id"] in set(cells)
        ]
        grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        for record in rows:
            key = (
                record["policy_rng_seed"],
                record["urdf_id"],
                record["physical_state_id"],
            )
            grouped[key].append(record)
        if not grouped:
            exact[policy_index] = np.nan
            boot[:, policy_index] = np.nan
            group_counts[policy_id] = 0
            continue
        values = []
        b0_shares = []
        for group_rows in grouped.values():
            values.append(np.mean([int(record["success"]) for record in group_rows]))
            counts = np.zeros(len(b0_ids), dtype=np.float64)
            for record in group_rows:
                counts[b0_lookup[str(record["base_point_id"])]] += 1.0
            b0_shares.append(counts / len(group_rows))
        value_array = np.asarray(values, dtype=np.float64)
        b0_share_array = np.asarray(b0_shares, dtype=np.float64)
        exact[policy_index] = float(np.mean(value_array))
        numerator_coefficients = b0_share_array.T @ value_array
        denominator_coefficients = b0_share_array.sum(axis=0)
        numerator = sampled_counts @ numerator_coefficients
        denominator = sampled_counts @ denominator_coefficients
        if np.any(denominator <= 0):
            raise ContractError("deduplicated bootstrap produced zero weight")
        boot[:, policy_index] = numerator / denominator
        group_counts[policy_id] = len(grouped)
    return exact, boot, {
        "grouping": "policy_rng_seed,urdf_id,physical_state_id",
        "duplicate_appearances_averaged_first": True,
        "unique_states_equal_weight_at_point_estimate": True,
        "bootstrap_weight_rule": "mean sampled B0 multiplicity across appearances",
        "unique_state_groups_by_policy": group_counts,
    }


def simultaneous_intervals(
    *,
    policy_ids: Sequence[str],
    standard_exact: np.ndarray,
    field_exact: np.ndarray,
    b0_exact: np.ndarray,
    standard_bootstrap: np.ndarray,
    field_bootstrap: np.ndarray,
    b0_bootstrap: np.ndarray,
    declared_family_size: int,
) -> dict[str, Any]:
    pairs = list(itertools.combinations(range(len(policy_ids)), 2))
    actual_family_size = 2 * len(pairs)
    if actual_family_size != declared_family_size:
        raise ContractError(
            f"simultaneous family is {actual_family_size}, "
            f"declared {declared_family_size}"
        )
    standard_point = np.asarray(
        [standard_exact[i] - standard_exact[j] for i, j in pairs]
    )
    field_point = np.asarray(
        [field_exact[i] - field_exact[j] for i, j in pairs]
    )
    b0_point = np.asarray([b0_exact[i] - b0_exact[j] for i, j in pairs])
    standard_draws = np.stack(
        [standard_bootstrap[:, i] - standard_bootstrap[:, j] for i, j in pairs],
        axis=1,
    )
    field_draws = np.stack(
        [field_bootstrap[:, i] - field_bootstrap[:, j] for i, j in pairs],
        axis=1,
    )
    b0_draws = np.stack(
        [b0_bootstrap[:, i] - b0_bootstrap[:, j] for i, j in pairs],
        axis=1,
    )
    centered = np.concatenate(
        [
            standard_draws - standard_point,
            field_draws - field_point,
        ],
        axis=1,
    )
    max_error = np.max(np.abs(centered), axis=1)
    critical = float(np.quantile(max_error, 0.95, method="higher"))

    rows = []
    for pair_index, (i, j) in enumerate(pairs):
        std_interval = [
            float(standard_point[pair_index] - critical),
            float(standard_point[pair_index] + critical),
        ]
        field_interval = [
            float(field_point[pair_index] - critical),
            float(field_point[pair_index] + critical),
        ]
        b0_error = np.abs(b0_draws[:, pair_index] - b0_point[pair_index])
        b0_radius = float(np.quantile(b0_error, 0.95, method="higher"))
        b0_interval = [
            float(b0_point[pair_index] - b0_radius),
            float(b0_point[pair_index] + b0_radius),
        ]
        pair_name = f"{policy_ids[i]}__minus__{policy_ids[j]}"
        rows.append(
            {
                "pair": pair_name,
                "policies": [policy_ids[i], policy_ids[j]],
                "standard": {
                    "point": float(standard_point[pair_index]),
                    "familywise_95": std_interval,
                },
                "field": {
                    "point": float(field_point[pair_index]),
                    "familywise_95": field_interval,
                },
                "B0_descriptive": {
                    "point": float(b0_point[pair_index]),
                    "rowwise_centered_95": b0_interval,
                },
            }
        )
    return {
        "procedure": "max_abs_centered_error",
        "quantile": 0.95,
        "quantile_method": "higher",
        "family_size": actual_family_size,
        "critical_radius": critical,
        "rows": rows,
    }


def _point_comparison(
    baseline: np.ndarray,
    field: np.ndarray,
    real_point: np.ndarray,
) -> dict[str, float | None]:
    delta_tau = kendall_tau_b(field, real_point) - kendall_tau_b(
        baseline, real_point
    )
    return {
        "Delta_M_gt": mmrv(baseline, real_point, "gt")["value"]
        - mmrv(field, real_point, "gt")["value"],
        "Delta_M_lt": mmrv(baseline, real_point, "lt")["value"]
        - mmrv(field, real_point, "lt")["value"],
        "Delta_tau": _finite_or_none(delta_tau),
    }


def lopo_peer_masks(
    records: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    real_primary_cells: Sequence[str],
) -> dict[str, Any]:
    policy_ids = list(spec["policy_ids"])
    urdf_ids = list(spec["urdf_ids"])
    seeds = {key: list(value) for key, value in spec["policy_rng_seeds"].items()}
    output: dict[str, Any] = {}

    def reaches(policy_id: str, cell_id: str) -> bool:
        for seed in seeds[policy_id]:
            for urdf_id in urdf_ids:
                arm_rows = [
                    record
                    for record in records
                    if record["endpoint"] == spec["field_endpoint"]
                    and record["policy_id"] == policy_id
                    and record["policy_rng_seed"] == seed
                    and record["urdf_id"] == urdf_id
                    and record["canonical_cell_id"] == cell_id
                ]
                if len(arm_rows) != 6:
                    raise ContractError(
                        f"LOPO peer arm incomplete: "
                        f"{policy_id}/{cell_id}/{urdf_id}/{seed}"
                    )
                if sum(int(record["success"]) for record in arm_rows) < 5:
                    return False
        return True

    reach_cache = {
        (policy_id, cell_id): reaches(policy_id, cell_id)
        for policy_id in policy_ids
        for cell_id in real_primary_cells
    }
    b0_ids = set(spec["b0_point_ids"])
    for first, second in itertools.combinations(policy_ids, 2):
        peers = [
            policy_id
            for policy_id in policy_ids
            if policy_id not in {first, second}
        ]
        cells = [
            cell_id
            for cell_id in real_primary_cells
            if any(reach_cache[(peer, cell_id)] for peer in peers)
        ]
        scores: dict[str, float | None] = {}
        for policy_id in (first, second):
            rows = [
                record
                for record in records
                if record["endpoint"] == spec["field_endpoint"]
                and record["policy_id"] == policy_id
                and record["canonical_cell_id"] in set(cells)
            ]
            scores[policy_id] = (
                float(
                    np.mean(
                        [
                            np.mean(
                                [
                                    int(record["success"])
                                    for record in rows
                                    if record["canonical_cell_id"] == cell_id
                                ]
                            )
                            for cell_id in cells
                        ]
                    )
                )
                if cells
                else None
            )
        b0_scores = {}
        for policy_id in (first, second):
            rows = [
                record
                for record in records
                if record["endpoint"] == spec["standard_endpoint"]
                and record["orientation"] == spec["standing_orientation"]
                and record["policy_id"] == policy_id
                and record["base_point_id"] in b0_ids
            ]
            b0_scores[policy_id] = float(
                np.mean([int(record["success"]) for record in rows])
            )
        key = f"{first}__vs__{second}"
        output[key] = {
            "pair": [first, second],
            "peer_policies": peers,
            "LOPO_reached_cell_ids": cells,
            "field_scores": scores,
            "field_contrast_first_minus_second": (
                None
                if not cells
                else float(scores[first]) - float(scores[second])
            ),
            "B0_contrast_first_minus_second": (
                b0_scores[first] - b0_scores[second]
            ),
            "gating": False,
        }
    return output


def leave_one_policy_diagnostics(
    *,
    policy_ids: Sequence[str],
    standard_exact: np.ndarray,
    b0_exact: np.ndarray,
    field_exact: np.ndarray,
    standard_bootstrap: np.ndarray,
    b0_bootstrap: np.ndarray,
    field_bootstrap: np.ndarray,
    real_draws: np.ndarray,
    real_point: np.ndarray,
    real_mean: np.ndarray,
    full_comparison_std: Mapping[str, Any],
    full_comparison_b0: Mapping[str, Any],
) -> dict[str, Any]:
    """Numeric leave-one-policy influence with the frozen draws/thresholds."""

    full_signs = np.asarray(
        [
            _sign_or_zero(
                full_comparison_std["point"]["M_gt"]["delta"]
            ),
            _sign_or_zero(
                full_comparison_std["point"]["M_lt"]["delta"]
            ),
            _sign_or_zero(full_comparison_std["g_tau"]),
            _sign_or_zero(
                full_comparison_b0["point"]["M_gt"]["delta"]
            ),
            _sign_or_zero(
                full_comparison_b0["point"]["M_lt"]["delta"]
            ),
            _sign_or_zero(full_comparison_b0["g_tau"]),
        ],
        dtype=np.int8,
    )
    results: dict[str, Any] = {}
    roster_sensitive = False
    for omitted_index, omitted_policy in enumerate(policy_ids):
        kept = [
            index for index in range(len(policy_ids))
            if index != omitted_index
        ]
        std_cmp = compare_endpoints(
            baseline_name="S_std",
            baseline_exact=standard_exact[kept],
            field_exact=field_exact[kept],
            baseline_bootstrap=standard_bootstrap[:, kept],
            field_bootstrap=field_bootstrap[:, kept],
            real_draws=real_draws[:, kept],
            real_point=real_point[kept],
            real_mean=real_mean[kept],
        )
        b0_cmp = compare_endpoints(
            baseline_name="S_B0",
            baseline_exact=b0_exact[kept],
            field_exact=field_exact[kept],
            baseline_bootstrap=b0_bootstrap[:, kept],
            field_bootstrap=field_bootstrap[:, kept],
            real_draws=real_draws[:, kept],
            real_point=real_point[kept],
            real_mean=real_mean[kept],
        )
        signs = np.asarray(
            [
                _sign_or_zero(std_cmp["point"]["M_gt"]["delta"]),
                _sign_or_zero(std_cmp["point"]["M_lt"]["delta"]),
                _sign_or_zero(std_cmp["g_tau"]),
                _sign_or_zero(b0_cmp["point"]["M_gt"]["delta"]),
                _sign_or_zero(b0_cmp["point"]["M_lt"]["delta"]),
                _sign_or_zero(b0_cmp["g_tau"]),
            ],
            dtype=np.int8,
        )
        sign_change = bool(np.any(signs != full_signs))
        roster_sensitive = roster_sensitive or sign_change
        results[str(omitted_policy)] = {
            "policy_ids": [
                policy_ids[index] for index in kept
            ],
            "field_vs_standard": std_cmp,
            "field_vs_B0": b0_cmp,
            "sign_change_or_zero_vs_full": sign_change,
            "gating": False,
        }
    return {
        "results": results,
        "roster_sensitive": roster_sensitive,
        "gating": False,
    }


def influence_diagnostics(
    *,
    records: Sequence[Mapping[str, Any]],
    spec: Mapping[str, Any],
    mask_cells: Sequence[str],
    standard_exact: np.ndarray,
    b0_exact: np.ndarray,
    real_point: np.ndarray,
) -> dict[str, Any]:
    policy_ids = list(spec["policy_ids"])
    leave_cell: dict[str, Any] = {}
    for omitted in mask_cells:
        kept = [cell for cell in mask_cells if cell != omitted]
        if not kept:
            leave_cell[omitted] = {"defined": False}
            continue
        arrays = build_analysis_arrays(records, spec, kept)
        leave_cell[omitted] = {
            "defined": True,
            "field_vs_standard": _point_comparison(
                standard_exact, arrays["S_field"], real_point
            ),
            "field_vs_B0": _point_comparison(
                b0_exact, arrays["S_field"], real_point
            ),
        }

    field_rows = [
        record
        for record in records
        if record["endpoint"] == spec["field_endpoint"]
        and record["canonical_cell_id"] in set(mask_cells)
    ]
    positions = sorted(
        {
            (
                str(record["requested_x_decimal"]),
                str(record["requested_y_decimal"]),
            )
            for record in field_rows
        }
    )
    leave_position: dict[str, Any] = {}
    for x_value, y_value in positions:
        filtered = [
            record
            for record in records
            if not (
                record["endpoint"] == spec["field_endpoint"]
                and record["canonical_cell_id"] in set(mask_cells)
                and record["requested_x_decimal"] == x_value
                and record["requested_y_decimal"] == y_value
            )
        ]
        field_scores = []
        defined = True
        for policy_id in policy_ids:
            cell_means = []
            for cell_id in mask_cells:
                rows = [
                    record
                    for record in filtered
                    if record["endpoint"] == spec["field_endpoint"]
                    and record["policy_id"] == policy_id
                    and record["canonical_cell_id"] == cell_id
                ]
                if not rows:
                    defined = False
                    break
                cell_means.append(
                    np.mean([int(record["success"]) for record in rows])
                )
            field_scores.append(float(np.mean(cell_means)) if defined else np.nan)
        key = f"x={x_value},y={y_value}"
        leave_position[key] = (
            {
                "defined": True,
                "field_vs_standard": _point_comparison(
                    standard_exact, np.asarray(field_scores), real_point
                ),
                "field_vs_B0": _point_comparison(
                    b0_exact, np.asarray(field_scores), real_point
                ),
            }
            if defined
            else {"defined": False}
        )
    return {
        "leave_one_cell_out": leave_cell,
        "leave_one_unique_position_out": leave_position,
    }


def _score(records: Sequence[Mapping[str, Any]]) -> float:
    if not records:
        raise ContractError("cannot score an empty endpoint")
    return sum(int(record["success"]) for record in records) / len(records)


def _cell_balanced_score(
    records: Sequence[Mapping[str, Any]], cells: Sequence[str]
) -> float | None:
    if not cells:
        return None
    per_cell = []
    for cell_id in cells:
        rows = [
            record
            for record in records
            if record["canonical_cell_id"] == cell_id
        ]
        if not rows:
            raise ContractError(f"field endpoint lacks cell {cell_id}")
        per_cell.append(_score(rows))
    return sum(per_cell) / len(per_cell)


def build_endpoint_tables(
    records: Sequence[Mapping[str, Any]],
    analysis_spec: Mapping[str, Any],
    mask: Mapping[str, Any],
) -> dict[str, Any]:
    policy_ids = list(analysis_spec["policy_ids"])
    standard_endpoint = analysis_spec["standard_endpoint"]
    field_endpoint = analysis_spec["field_endpoint"]
    standing = analysis_spec["standing_orientation"]
    b0_ids = set(analysis_spec["b0_point_ids"])
    primary_all = list(analysis_spec["primary_cell_ids"])
    interstitial_all = list(analysis_spec["interstitial_cell_ids"])
    primary_mask = list(mask["reached_primary_cell_ids"])
    interstitial_mask = list(mask["reached_interstitial_cell_ids"])
    output: dict[str, Any] = {}

    for policy_id in policy_ids:
        standard_rows = [
            record
            for record in records
            if record["endpoint"] == standard_endpoint
            and record["orientation"] == standing
            and record["policy_id"] == policy_id
        ]
        b0_rows = [
            record
            for record in standard_rows
            if record["base_point_id"] in b0_ids
        ]
        field_rows = [
            record
            for record in records
            if record["endpoint"] == field_endpoint
            and record["policy_id"] == policy_id
        ]
        output[policy_id] = {
            "S_std": _score(standard_rows),
            "S_B0": _score(b0_rows),
            "S_field_mask": _cell_balanced_score(field_rows, primary_mask),
            "S_field_all5": _cell_balanced_score(field_rows, primary_all),
            "S_interstitial_mask": _cell_balanced_score(
                field_rows, interstitial_mask
            ),
            "S_interstitial_all3": _cell_balanced_score(
                field_rows, interstitial_all
            ),
            "n": {
                "S_std": len(standard_rows),
                "S_B0": len(b0_rows),
                "S_field_mask": sum(
                    record["canonical_cell_id"] in set(primary_mask)
                    for record in field_rows
                ),
                "S_field_all5": sum(
                    record["canonical_cell_id"] in set(primary_all)
                    for record in field_rows
                ),
            },
        }
    return output


def analyze(
    manifest: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    selection: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the full comparison on parsed records and a reference selection."""

    spec = manifest["analysis_spec"]
    records = list(records)
    episode_ids = [record["episode_id"] for record in records]
    expected_ids = [episode["episode_id"] for episode in manifest["episodes"]]
    if episode_ids != expected_ids:
        raise ContractError("records are not the complete episode list in order")
    endpoint_tables = build_endpoint_tables(records, spec, selection)

    policy_ids = list(spec["policy_ids"])
    mask_cells = list(selection["reached_primary_cell_ids"])
    all5_cells = list(spec["primary_cell_ids"])
    if not mask_cells:
        raise ContractError(
            "no extrapolative cell is reference-selected; the reference-selected "
            "ordering is undefined"
        )
    n_replicates = int(spec["n_replicates"])
    standard_indices, b0_indices = bootstrap_indices(
        n_replicates=n_replicates,
        n_standard_points=len(spec["official_point_ids"]),
        n_b0_points=len(spec["b0_point_ids"]),
        seed=int(spec["bootstrap_seed"]),
    )
    real_draws, real_mean = beta_draws(
        spec["real_counts"],
        policy_ids,
        n_replicates=n_replicates,
        seed=int(spec["beta_draw_seed"]),
    )
    real_point = observed_real_rates(spec["real_counts"], policy_ids)
    arrays_mask = build_analysis_arrays(records, spec, mask_cells)
    arrays_all5 = build_analysis_arrays(records, spec, all5_cells)
    standard_boot = _point_matrix_bootstrap(
        arrays_mask["standard_points"], standard_indices
    )
    b0_boot = _point_matrix_bootstrap(arrays_mask["b0_points"], b0_indices)
    field_mask_boot = _field_tensor_bootstrap(
        arrays_mask["field_cell_points"], b0_indices
    )
    field_all5_boot = _field_tensor_bootstrap(
        arrays_all5["field_cell_points"], b0_indices
    )

    # The per-checkpoint tables and the bootstrap arrays are computed by two
    # different code paths; they must agree exactly.
    for policy_index, policy_id in enumerate(policy_ids):
        for table_key, actual in (
            ("S_std", arrays_mask["S_std"][policy_index]),
            ("S_B0", arrays_mask["S_B0"][policy_index]),
            ("S_field_mask", arrays_mask["S_field"][policy_index]),
            ("S_field_all5", arrays_all5["S_field"][policy_index]),
        ):
            expected = endpoint_tables[policy_id][table_key]
            if expected is None or not math.isclose(
                float(expected), float(actual), rel_tol=0, abs_tol=1e-15
            ):
                raise ContractError(
                    f"endpoint table/analysis array drift: {policy_id}/{table_key}"
                )

    comparison_std = compare_endpoints(
        baseline_name="S_std",
        baseline_exact=arrays_mask["S_std"],
        field_exact=arrays_mask["S_field"],
        baseline_bootstrap=standard_boot,
        field_bootstrap=field_mask_boot,
        real_draws=real_draws,
        real_point=real_point,
        real_mean=real_mean,
    )
    comparison_b0 = compare_endpoints(
        baseline_name="S_B0",
        baseline_exact=arrays_mask["S_B0"],
        field_exact=arrays_mask["S_field"],
        baseline_bootstrap=b0_boot,
        field_bootstrap=field_mask_boot,
        real_draws=real_draws,
        real_point=real_point,
        real_mean=real_mean,
    )
    all5_std = compare_endpoints(
        baseline_name="S_std",
        baseline_exact=arrays_all5["S_std"],
        field_exact=arrays_all5["S_field"],
        baseline_bootstrap=standard_boot,
        field_bootstrap=field_all5_boot,
        real_draws=real_draws,
        real_point=real_point,
        real_mean=real_mean,
    )
    all5_b0 = compare_endpoints(
        baseline_name="S_B0",
        baseline_exact=arrays_all5["S_B0"],
        field_exact=arrays_all5["S_field"],
        baseline_bootstrap=b0_boot,
        field_bootstrap=field_all5_boot,
        real_draws=real_draws,
        real_point=real_point,
        real_mean=real_mean,
    )

    dedup_mask_exact, dedup_mask_boot, dedup_rule = deduplicated_field(
        records, spec, mask_cells, b0_indices
    )
    dedup_all5_exact, dedup_all5_boot, dedup_all5_rule = deduplicated_field(
        records, spec, all5_cells, b0_indices
    )
    dedup_std = compare_endpoints(
        baseline_name="S_std",
        baseline_exact=arrays_mask["S_std"],
        field_exact=dedup_mask_exact,
        baseline_bootstrap=standard_boot,
        field_bootstrap=dedup_mask_boot,
        real_draws=real_draws,
        real_point=real_point,
        real_mean=real_mean,
    )
    dedup_b0 = compare_endpoints(
        baseline_name="S_B0",
        baseline_exact=arrays_mask["S_B0"],
        field_exact=dedup_mask_exact,
        baseline_bootstrap=b0_boot,
        field_bootstrap=dedup_mask_boot,
        real_draws=real_draws,
        real_point=real_point,
        real_mean=real_mean,
    )
    dedup_all5_std = compare_endpoints(
        baseline_name="S_std",
        baseline_exact=arrays_all5["S_std"],
        field_exact=dedup_all5_exact,
        baseline_bootstrap=standard_boot,
        field_bootstrap=dedup_all5_boot,
        real_draws=real_draws,
        real_point=real_point,
        real_mean=real_mean,
    )
    dedup_all5_b0 = compare_endpoints(
        baseline_name="S_B0",
        baseline_exact=arrays_all5["S_B0"],
        field_exact=dedup_all5_exact,
        baseline_bootstrap=b0_boot,
        field_bootstrap=dedup_all5_boot,
        real_draws=real_draws,
        real_point=real_point,
        real_mean=real_mean,
    )
    intervals = simultaneous_intervals(
        policy_ids=policy_ids,
        standard_exact=arrays_mask["S_std"],
        field_exact=arrays_mask["S_field"],
        b0_exact=arrays_mask["S_B0"],
        standard_bootstrap=standard_boot,
        field_bootstrap=field_mask_boot,
        b0_bootstrap=b0_boot,
        declared_family_size=int(spec["simultaneous_interval_family_size"]),
    )

    # The fixed four-policy subset (the roster without the near-zero RT-1
    # begin checkpoint) and leave-one-policy-out share the exact same
    # draws/indices. Both need enough policies to compare; a smaller roster
    # (a synthetic one) reports them as None.
    subset_ids = ["rt1_15pct", "rt1_converged", "rt1_x", "octo_base"]
    subset = None
    if all(policy_id in policy_ids for policy_id in subset_ids):
        subset_indices = [policy_ids.index(policy_id) for policy_id in subset_ids]
        subset = {
            "policy_ids": subset_ids,
            "field_vs_standard": compare_endpoints(
                baseline_name="S_std",
                baseline_exact=arrays_mask["S_std"][subset_indices],
                field_exact=arrays_mask["S_field"][subset_indices],
                baseline_bootstrap=standard_boot[:, subset_indices],
                field_bootstrap=field_mask_boot[:, subset_indices],
                real_draws=real_draws[:, subset_indices],
                real_point=real_point[subset_indices],
                real_mean=real_mean[subset_indices],
            ),
            "field_vs_B0": compare_endpoints(
                baseline_name="S_B0",
                baseline_exact=arrays_mask["S_B0"][subset_indices],
                field_exact=arrays_mask["S_field"][subset_indices],
                baseline_bootstrap=b0_boot[:, subset_indices],
                field_bootstrap=field_mask_boot[:, subset_indices],
                real_draws=real_draws[:, subset_indices],
                real_point=real_point[subset_indices],
                real_mean=real_mean[subset_indices],
            ),
        }
    leave_policy = None
    if len(policy_ids) >= 3:
        leave_policy = leave_one_policy_diagnostics(
            policy_ids=policy_ids,
            standard_exact=arrays_mask["S_std"],
            b0_exact=arrays_mask["S_B0"],
            field_exact=arrays_mask["S_field"],
            standard_bootstrap=standard_boot,
            b0_bootstrap=b0_boot,
            field_bootstrap=field_mask_boot,
            real_draws=real_draws,
            real_point=real_point,
            real_mean=real_mean,
            full_comparison_std=comparison_std,
            full_comparison_b0=comparison_b0,
        )
    diagnostics = influence_diagnostics(
        records=records,
        spec=spec,
        mask_cells=mask_cells,
        standard_exact=arrays_mask["S_std"],
        b0_exact=arrays_mask["S_B0"],
        real_point=real_point,
    )
    return {
        "n_episodes": len(records),
        "reference_selected_cells": mask_cells,
        "endpoint_tables": endpoint_tables,
        "analysis": {
            "semantics": {
                "MMRV_arguments": ["perf_sim", "perf_real"],
                "MMRV_weight": "abs(R_i-R_j)",
                "MMRV_relations": ["strict_gt", "strict_lt"],
                "joint_probability_name": "JOINT POSTERIOR-BOOTSTRAP SUPPORT",
            },
            "seeds": {
                "beta": int(spec["beta_draw_seed"]),
                "bootstrap": int(spec["bootstrap_seed"]),
                "replicates": n_replicates,
            },
            "bootstrap_plan": {
                "standard_indices_sha256": sha256_bytes(
                    standard_indices.tobytes()
                ),
                "b0_shared_indices_sha256": sha256_bytes(b0_indices.tobytes()),
                "S_B0_and_S_field_share_exact_indices": True,
                "common_across_policies_and_urdfs": True,
                "cells_urdfs_policy_seeds_resampled": False,
            },
            "real_posterior_mean": {
                policy_id: float(real_mean[index])
                for index, policy_id in enumerate(policy_ids)
            },
            "real_observed_k_over_N": {
                policy_id: float(real_point[index])
                for index, policy_id in enumerate(policy_ids)
            },
            "primary": {
                "field_vs_standard": comparison_std,
                "field_vs_B0": comparison_b0,
            },
            "kendall_joint_uncertainty_sensitivity": {
                "field_vs_standard": comparison_std[
                    "kendall_joint_uncertainty_sensitivity"
                ],
                "field_vs_B0": comparison_b0[
                    "kendall_joint_uncertainty_sensitivity"
                ],
            },
            "S_field_all5": {
                "field_vs_standard": all5_std,
                "field_vs_B0": all5_b0,
            },
            "deduplicated_sensitivity": {
                "mask_rule": dedup_rule,
                "all5_rule": dedup_all5_rule,
                "S_field_mask": {
                    policy_id: float(dedup_mask_exact[index])
                    for index, policy_id in enumerate(policy_ids)
                },
                "S_field_all5": {
                    policy_id: float(dedup_all5_exact[index])
                    for index, policy_id in enumerate(policy_ids)
                },
                "mask_field_vs_standard": dedup_std,
                "mask_field_vs_B0": dedup_b0,
                "all5_field_vs_standard": dedup_all5_std,
                "all5_field_vs_B0": dedup_all5_b0,
            },
            "simultaneous_contrasts": intervals,
            "fixed_four_policy_subset": subset,
            "leave_one_policy_out": leave_policy,
            "LOPO_peer_masks": lopo_peer_masks(records, spec, all5_cells),
            **diagnostics,
        },
    }


def summary_lines(result: Mapping[str, Any]) -> list[str]:
    """Human-readable summary of the numbers the paper reports."""

    tables = result["endpoint_tables"]
    primary = result["analysis"]["primary"]["field_vs_standard"]
    point = primary["point"]
    real = result["analysis"]["real_observed_k_over_N"]
    lines = [
        "reference-selected cells: " + ", ".join(result["reference_selected_cells"]),
        f"{'policy':14s} {'S_std':>7s} {'S_B0':>7s} {'S_ref':>7s} {'n_std':>6s} {'n_ref':>6s} {'real':>6s}",
    ]
    for policy_id, table in tables.items():
        lines.append(
            f"{policy_id:14s} {table['S_std']:7.4f} {table['S_B0']:7.4f} "
            f"{table['S_field_mask']:7.4f} {table['n']['S_std']:6d} "
            f"{table['n']['S_field_mask']:6d} {real[policy_id]:6.2f}"
        )
    lines.append(
        f"Kendall tau-b vs real: standard {point['tau_baseline']:.4f}, "
        f"reference-selected {point['tau_field']:.4f}"
    )
    for relation in ("gt", "lt"):
        metric = point[f"M_{relation}"]
        lines.append(
            f"MMRV ({relation}) vs real: standard {metric['baseline']['value']:.4f}, "
            f"reference-selected {metric['field']['value']:.4f}, "
            f"difference {metric['delta']:+.4f}"
        )
    for name, label in (
        ("R_only", "real-count posterior only"),
        ("joint_posterior_bootstrap_support", "joint posterior and placement bootstrap"),
    ):
        for relation in ("gt", "lt"):
            summary = primary[name][f"Delta_M_{relation}"]["summary"]
            lines.append(
                f"MMRV difference ({relation}), {label}: mean {summary['mean']:+.4f}, "
                f"95% interval [{summary['q025']:+.4f}, {summary['q975']:+.4f}]"
            )
    return lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=Path, default=EPISODE_LIST_PATH)
    parser.add_argument("--parsed", type=Path, required=True, help="output of parse_results.py")
    parser.add_argument("--selection", type=Path, required=True, help="output of select_conditions.py")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = load_episode_list(args.episodes)
        parsed = load_json_strict(args.parsed)
        selection = load_json_strict(args.selection)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("records"), list):
            raise ContractError("parsed artifact must be an object with a records list")
        if not isinstance(selection, dict):
            raise ContractError("selection artifact must be an object")
        if parsed.get("status") != "COMPLETE":
            raise ContractError("parsed records are incomplete; run the missing episodes first")
        result = analyze(manifest, parsed["records"], selection)
        atomic_write_json(args.output, result)
    except (ContractError, OSError, ValueError, ArithmeticError) as exc:
        print(f"ANALYSIS_ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    for line in summary_lines(result):
        print(line)
    print(f"ANALYSIS_WRITTEN {args.output.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
