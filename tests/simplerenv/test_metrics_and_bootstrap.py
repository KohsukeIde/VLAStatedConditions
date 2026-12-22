from __future__ import annotations

import math

import numpy as np
import pytest

from analyze import (
    _field_tensor_bootstrap,
    _point_matrix_bootstrap,
    beta_draws,
    bootstrap_indices,
    compare_endpoints,
    deduplicated_field,
    kendall_tau_b,
    mmrv,
    mmrv_batch,
    observed_real_rates,
    plus_one_probability,
)


def test_mmrv_hand_computed_identity_and_full_reversal() -> None:
    real = [0.9, 0.7, 0.5, 0.3, 0.1]
    for relation in ("gt", "lt"):
        identity = mmrv(real, real, relation)
        assert identity["value"] == 0
        assert identity["per_policy_contributions"] == [0, 0, 0, 0, 0]

        reversal = mmrv(list(reversed(real)), real, relation)
        assert reversal["per_policy_contributions"] == pytest.approx(
            [0.8, 0.6, 0.4, 0.6, 0.8]
        )
        assert reversal["value"] == pytest.approx(0.64)


def test_mmrv_tie_case_has_different_strict_forms() -> None:
    # Hand calculation:
    # M^> contributions = [.8,.6,.4,.2,.8] -> .56
    # M^< contributions = [.8,.6,.4,.6,.8] -> .64
    sim = [0, 0, 0, 0, 1]
    real = [0.8, 0.6, 0.4, 0.2, 0.0]
    greater = mmrv(sim, real, "gt")
    less = mmrv(sim, real, "lt")
    assert greater["per_policy_contributions"] == pytest.approx(
        [0.8, 0.6, 0.4, 0.2, 0.8]
    )
    assert less["per_policy_contributions"] == pytest.approx(
        [0.8, 0.6, 0.4, 0.6, 0.8]
    )
    assert greater["value"] == pytest.approx(0.56)
    assert less["value"] == pytest.approx(0.64)
    assert greater["value"] != less["value"]
    assert greater["tied_pair_count_sim"] == 6
    assert greater["distinct_sim_score_levels"] == 2
    assert greater["tied_pair_count_real"] == 0


def test_mmrv_batch_matches_scalar_both_forms() -> None:
    sim = np.asarray([[0, 0, 0, 0, 1], [5, 4, 3, 2, 1]], dtype=float)
    real = np.asarray([0.8, 0.6, 0.4, 0.2, 0.0], dtype=float)
    for relation in ("gt", "lt"):
        expected = np.asarray(
            [mmrv(row, real, relation)["value"] for row in sim]
        )
        assert np.array_equal(mmrv_batch(sim, real, relation), expected)


def test_kendall_tau_b_known_orderings_and_constant_fail_closed() -> None:
    values = [1, 2, 3, 4, 5]
    assert kendall_tau_b(values, values) == pytest.approx(1.0)
    assert kendall_tau_b(values, list(reversed(values))) == pytest.approx(-1.0)
    assert math.isnan(kendall_tau_b([1, 1, 1, 1, 1], values))


def test_plus_one_probability_mcse_and_strict_equality_rule() -> None:
    result = plus_one_probability(np.asarray([True, False, False]))
    assert result["strict_successes"] == 1
    assert result["replicates"] == 3
    assert result["probability_plus_one"] == pytest.approx(0.5)
    assert result["mc_standard_error"] == pytest.approx(math.sqrt(0.25 / 3))

    # Equality is not a success: zero deltas contribute only the +1 correction.
    zero_delta = np.zeros(4)
    equality = plus_one_probability(zero_delta > 0)
    assert equality["strict_successes"] == 0
    assert equality["probability_plus_one"] == pytest.approx(1 / 5)


def test_beta_draws_and_observed_vs_jeffreys_point_values_are_reproducible() -> None:
    counts = {"a": [5, 25], "b": [21, 25]}
    first_draws, first_means = beta_draws(
        counts, ["a", "b"], n_replicates=64, seed=20260722
    )
    second_draws, second_means = beta_draws(
        counts, ["a", "b"], n_replicates=64, seed=20260722
    )
    assert np.array_equal(first_draws, second_draws)
    assert np.array_equal(first_means, second_means)
    assert first_means == pytest.approx([(5.5 / 26), (21.5 / 26)])
    observed = observed_real_rates(counts, ["a", "b"])
    assert observed == pytest.approx([5 / 25, 21 / 25])
    assert not np.array_equal(observed, first_means)


def test_bootstrap_named_substreams_are_reproducible_and_distinct() -> None:
    first_std, first_b0 = bootstrap_indices(
        n_replicates=32,
        n_standard_points=25,
        n_b0_points=6,
        seed=20260723,
    )
    second_std, second_b0 = bootstrap_indices(
        n_replicates=32,
        n_standard_points=25,
        n_b0_points=6,
        seed=20260723,
    )
    assert np.array_equal(first_std, second_std)
    assert np.array_equal(first_b0, second_b0)
    assert first_std.shape == (32, 25)
    assert first_b0.shape == (32, 6)
    assert np.all((0 <= first_std) & (first_std < 25))
    assert np.all((0 <= first_b0) & (first_b0 < 6))
    # A separate named standard stream is not a prefix reuse of the B0 stream.
    assert not np.array_equal(first_std[:, :6], first_b0)


def test_b0_and_field_use_the_exact_same_index_array() -> None:
    _standard_indices, b0_indices = bootstrap_indices(
        n_replicates=20,
        n_standard_points=25,
        n_b0_points=6,
        seed=20260723,
    )
    points = np.asarray(
        [
            [0, 1, 0, 1, 0, 1],
            [1, 1, 0, 0, 1, 0],
        ],
        dtype=float,
    )
    b0_draws = _point_matrix_bootstrap(points, b0_indices)
    one_cell_field = points[:, None, :]
    field_draws = _field_tensor_bootstrap(one_cell_field, b0_indices)
    assert np.array_equal(b0_draws, field_draws)


def test_one_b0_draw_is_applied_to_every_fixed_field_cell() -> None:
    indices = np.asarray([[0, 0], [1, 1], [0, 1]], dtype=np.int8)
    # [policy=1, cells=2, B0 points=2]
    tensor = np.asarray([[[0.0, 1.0], [0.5, 1.0]]])
    draws = _field_tensor_bootstrap(tensor, indices)
    # Each replicate first applies the same sampled point IDs to both cells,
    # then averages over the fixed cells and sampled B0 positions.
    assert draws[:, 0] == pytest.approx([0.25, 1.0, 0.625])


def test_point_indices_are_common_across_policies() -> None:
    _standard_indices, b0_indices = bootstrap_indices(
        n_replicates=20,
        n_standard_points=25,
        n_b0_points=6,
        seed=20260723,
    )
    base = np.arange(6, dtype=float)
    matrix = np.stack([base, base + 10.0])
    draws = _point_matrix_bootstrap(matrix, b0_indices)
    assert draws[:, 1] - draws[:, 0] == pytest.approx(np.full(20, 10.0))


def test_compare_endpoints_uses_observed_real_for_points_and_mean_for_sim_only() -> None:
    baseline = np.asarray([0.9, 0.5, 0.1, 0.4, 0.2])
    field = np.asarray([0.8, 0.6, 0.2, 0.3, 0.1])
    real_point = np.asarray([0.84, 0.80, 0.72, 0.24, 0.20])
    real_mean = np.asarray([21.5, 20.5, 18.5, 6.5, 5.5]) / 26
    baseline_boot = np.repeat(baseline[None, :], 8, axis=0)
    field_boot = np.repeat(field[None, :], 8, axis=0)
    real_draws = np.repeat(real_point[None, :], 8, axis=0)
    result = compare_endpoints(
        baseline_name="S_std",
        baseline_exact=baseline,
        field_exact=field,
        baseline_bootstrap=baseline_boot,
        field_bootstrap=field_boot,
        real_draws=real_draws,
        real_point=real_point,
        real_mean=real_mean,
    )
    expected_point = (
        mmrv(baseline, real_point, "gt")["value"]
        - mmrv(field, real_point, "gt")["value"]
    )
    expected_sim = (
        mmrv(baseline, real_mean, "gt")["value"]
        - mmrv(field, real_mean, "gt")["value"]
    )
    assert result["point"]["M_gt"]["delta"] == pytest.approx(expected_point)
    assert result["sim_only"]["Delta_M_gt"]["summary"]["mean"] == pytest.approx(
        expected_sim
    )


def test_q_m_uses_literal_minimum_of_unequal_strict_form_supports() -> None:
    real = np.asarray([0.0, 0.0, 0.0, 0.0, 1.0])
    both_positive_baseline = [0.0, 0.0, 0.0, 0.0, 0.0]
    both_positive_field = [0.0, 1.0, 1.0, 0.0, 2.0]
    gt_only_baseline = [0.0, 1.0, 0.0, 2.0, 1.0]
    gt_only_field = [0.0, 0.0, 0.0, 0.0, 0.0]
    neither_baseline = [0.0, 0.0, 0.0, 0.0, 0.0]
    neither_field = [0.0, 0.0, 0.0, 1.0, 0.0]

    # Hand-evaluating the two strict MMRV forms gives positive-delta masks
    # [T,T,T,T,F] for "gt" and [T,T,F,F,F] for "lt".
    baseline_bootstrap = np.asarray(
        [
            both_positive_baseline,
            both_positive_baseline,
            gt_only_baseline,
            gt_only_baseline,
            neither_baseline,
        ]
    )
    field_bootstrap = np.asarray(
        [
            both_positive_field,
            both_positive_field,
            gt_only_field,
            gt_only_field,
            neither_field,
        ]
    )
    result = compare_endpoints(
        baseline_name="S_std",
        baseline_exact=np.asarray(gt_only_baseline),
        field_exact=np.asarray(gt_only_field),
        baseline_bootstrap=baseline_bootstrap,
        field_bootstrap=field_bootstrap,
        real_draws=np.repeat(real[None, :], 5, axis=0),
        real_point=real,
        real_mean=real,
    )
    gt_support = result["joint_posterior_bootstrap_support"]["Delta_M_gt"][
        "support_positive"
    ]
    lt_support = result["joint_posterior_bootstrap_support"]["Delta_M_lt"][
        "support_positive"
    ]
    assert gt_support["strict_successes"] == 4
    assert gt_support["probability_plus_one"] == pytest.approx(5 / 6)
    assert lt_support["strict_successes"] == 2
    assert lt_support["probability_plus_one"] == pytest.approx(3 / 6)
    assert result["q_M"] == pytest.approx(0.5)


def test_g_tau_is_hand_computed_r_only_and_not_joint_or_sim_only() -> None:
    ascending = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5])
    descending = ascending[::-1]
    real_draws = np.stack([ascending, descending, descending])
    # The simulator bootstrap is deliberately identical for both endpoints.
    # Thus joint and sim-only Kendall deltas are zero, while the exact-vector
    # R-only deltas are [-2,+2,+2], whose mean is 2/3.
    identical_simulator_draws = np.repeat(ascending[None, :], 3, axis=0)
    result = compare_endpoints(
        baseline_name="S_std",
        baseline_exact=ascending,
        field_exact=descending,
        baseline_bootstrap=identical_simulator_draws,
        field_bootstrap=identical_simulator_draws,
        real_draws=real_draws,
        real_point=ascending,
        real_mean=ascending,
    )
    assert result["g_tau"] == pytest.approx(2 / 3)
    assert result["R_only"]["Delta_tau"]["mean"] == pytest.approx(2 / 3)
    assert result["joint_posterior_bootstrap_support"]["Delta_tau"][
        "summary"
    ]["mean"] == pytest.approx(0.0)
    assert result["sim_only"]["Delta_tau"]["mean"] == pytest.approx(0.0)
    sensitivity = result["kendall_joint_uncertainty_sensitivity"]
    assert sensitivity["mean"] == pytest.approx(0.0)
    assert sensitivity["mc_standard_error_of_mean"] == pytest.approx(0.0)
    assert sensitivity["exact_vector_g_tau"] == pytest.approx(2 / 3)
    assert sensitivity["disagreement_with_exact_vector_g_tau"] is True
    assert "DISAGREES" in sensitivity["disclosure"]
    assert sensitivity["gating"] is False


def test_positive_deltas_literally_favor_the_field_endpoint() -> None:
    real = np.asarray([0.9, 0.7, 0.5, 0.3, 0.1])
    baseline = real[::-1]
    field = real.copy()
    n = 6
    result = compare_endpoints(
        baseline_name="S_std",
        baseline_exact=baseline,
        field_exact=field,
        baseline_bootstrap=np.repeat(baseline[None, :], n, axis=0),
        field_bootstrap=np.repeat(field[None, :], n, axis=0),
        real_draws=np.repeat(real[None, :], n, axis=0),
        real_point=real,
        real_mean=real,
    )
    assert result["point"]["M_gt"]["delta"] > 0
    assert result["point"]["M_lt"]["delta"] > 0
    assert result["point"]["Delta_tau"] == pytest.approx(2.0)
    assert result["q_M"] == pytest.approx(1.0)
    assert result["g_tau"] == pytest.approx(2.0)


def test_deduplicated_field_averages_appearances_then_unique_states() -> None:
    spec = {
        "policy_ids": ["p"],
        "b0_point_ids": ["p0", "p1"],
        "field_endpoint": "field",
    }
    rows = [
        {
            "endpoint": "field",
            "policy_id": "p",
            "canonical_cell_id": "c1",
            "base_point_id": "p0",
            "policy_rng_seed": 0,
            "urdf_id": "u",
            "physical_state_id": "A",
            "success": True,
        },
        {
            "endpoint": "field",
            "policy_id": "p",
            "canonical_cell_id": "c2",
            "base_point_id": "p1",
            "policy_rng_seed": 0,
            "urdf_id": "u",
            "physical_state_id": "A",
            "success": False,
        },
        {
            "endpoint": "field",
            "policy_id": "p",
            "canonical_cell_id": "c1",
            "base_point_id": "p1",
            "policy_rng_seed": 0,
            "urdf_id": "u",
            "physical_state_id": "B",
            "success": True,
        },
        {
            "endpoint": "field",
            "policy_id": "p",
            "canonical_cell_id": "c2",
            "base_point_id": "p0",
            "policy_rng_seed": 0,
            "urdf_id": "u",
            "physical_state_id": "C",
            "success": False,
        },
    ]
    indices = np.asarray([[0, 1], [0, 0], [1, 1]], dtype=np.int8)
    exact, bootstrap, rule = deduplicated_field(
        rows, spec, ["c1", "c2"], indices
    )
    # A=(1+0)/2, B=1, C=0.  Exact equal-state weighting is 1/2.
    assert exact[0] == pytest.approx(0.5)
    # For sampled B0 multiplicities (1,1), (2,0), and (0,2), the literal
    # weighted ratios are 1.5/3, 0.5/3, and 2.5/3 respectively.
    assert bootstrap[:, 0] == pytest.approx([0.5, 1 / 6, 5 / 6])
    assert rule["duplicate_appearances_averaged_first"] is True
    assert rule["unique_state_groups_by_policy"] == {"p": 3}
