import hashlib
from pathlib import Path

import numpy as np
import pytest

from certification_data import default_input_paths
from make_inversion_familywise import (
    CANONICAL_TAU,
    PRIMARY_WITNESS,
    RANKED_POLICIES,
    _rowwise_contrasts,
    generate_artifacts,
    holm_adjust,
    max_t_critical_value,
    simultaneous_side_inference,
)
from make_multitask_certification_table import default_multitask_paths


# Discovery provenance remains task-generic and is intentionally outside
# confirmatory runtime coverage.
pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def _production_args():
    if not RESULTS_DIR.is_dir():
        pytest.skip("needs per-episode results from a run of experiments/states")
    return default_input_paths(RESULTS_DIR), default_multitask_paths(RESULTS_DIR)


def test_full_family_covers_all_60_and_exposes_unselected_nominal_inversion():
    artifacts, payload = generate_artifacts(
        *_production_args(), replicates=2_000, random_seed=17_072_026
    )

    assert payload["metadata"]["accepted_rows"]["total"] == 900
    assert payload["metadata"]["ranked_policies"] == list(RANKED_POLICIES)
    assert payload["metadata"]["pair_task_family_size"] == 60
    assert payload["metadata"]["bench_effect_family_size"] == 60
    assert payload["metadata"]["field_effect_family_size"] == 60
    assert payload["summary"]["total_contrasts"] == 60
    assert payload["summary"]["point_sign_oppositions"] == 16
    assert payload["summary"]["nominal_inversions"] == 3
    assert payload["summary"]["registered_candidate_nominal_inversions"] == 2

    nominal_ids = {
        row["id"] for row in payload["contrasts"] if row["nominal_inversion"]
    }
    assert nominal_ids == {
        "task2_pi05_minus_pi0",
        "task7_smolvla_minus_smolvlap",
        "task9_pi05_minus_smolvlap",
    }
    task7 = next(row for row in payload["contrasts"] if row["task"] == 7 and row["nominal_inversion"])
    assert task7["registered_candidate"] is None
    assert "outside the six selected candidates" in task7["hypothesis_annotation"]
    assert task7["bootstrap_degenerate_zero_variance"] is True
    assert task7["zero_bootstrap_variance_endpoints"] == [
        "bench",
        "reference_reached_field",
    ]
    assert task7["survivor_evidence_class"] == (
        "convention-driven-zero-bootstrap-variance"
    )
    assert "degenerate: zero bootstrap variance; p at plus-one floor" in task7[
        "hypothesis_annotation"
    ]
    assert all(
        task7[side]["degeneracy_annotation"]
        == "degenerate: zero bootstrap variance; p at plus-one floor"
        for side in ("bench", "reference_reached_field")
    )
    assert payload["summary"]["familywise_surviving_inversions"] == 2
    assert payload["summary"][
        "evidence_backed_familywise_surviving_inversions"
    ] == 1
    assert payload["summary"][
        "convention_driven_zero_variance_familywise_surviving_inversions"
    ] == 1

    task9 = payload["headline_verdicts"]["task9_pi0.5_vs_SmolVLA+"]
    task2 = payload["headline_verdicts"]["task2_pi0.5_vs_pi0"]
    assert task9["familywise_survives"] is True
    assert task9["survivor_evidence_class"] == "evidence-backed-nondegenerate"
    assert task2["familywise_survives"] is False
    assert "Holm p <=" in artifacts["inversion_multiplicity.md"]
    assert "one evidence-backed nondegenerate survivor (task 9)" in artifacts[
        "inversion_multiplicity.md"
    ]

    full_table_rows = [
        line
        for line in artifacts["inversion_multiplicity.md"].splitlines()
        if line.startswith("| ") and " - " in line and line.split("|")[1].strip().isdigit()
    ]
    assert len(full_table_rows) == 66  # six candidate rows + the complete 60-row log


def test_familywise_outputs_are_seed_deterministic_and_candidates_are_complete():
    first, payload = generate_artifacts(
        *_production_args(), replicates=1_000, random_seed=60017
    )
    second, _ = generate_artifacts(
        *_production_args(), replicates=1_000, random_seed=60017
    )
    assert {
        name: hashlib.sha256(text.encode()).hexdigest()
        for name, text in first.items()
    } == {
        name: hashlib.sha256(text.encode()).hexdigest()
        for name, text in second.items()
    }
    assert len(payload["candidates"]) == 6
    assert {
        row["id"] for row in payload["candidates"] if row["nominal_inversion"]
    } == {"task2_pi05_minus_pi0", "task9_smolvlap_minus_pi05"}
    assert all(
        "holm_adjusted_p_value" in row[side]
        for row in payload["contrasts"]
        for side in ("bench", "reference_reached_field")
    )
    assert all(row["hypothesis_annotation"] for row in payload["contrasts"])


def test_holm_adjustment_is_monotone_in_sorted_order():
    raw = [0.01, 0.04, 0.03, 1.0]
    adjusted = holm_adjust(raw)
    assert adjusted == [0.04, 0.09, 0.09, 1.0]


def test_point_opposition_uses_unrounded_estimates():
    source = {
        "matrices": {
            str(task): {
                policy: np.full((3, 6), 0.5) for policy in RANKED_POLICIES
            }
            for task in range(10)
        }
    }
    source["matrices"]["0"]["pi0.5"][:, 0] = 0.5000004
    source["matrices"]["0"]["pi0.5"][:, 1] = 0.4999996
    mask = {"certified_cells": [{"dx": 0.04, "dy": 0.0}]}
    tau_payload = {
        "records": {
            f"{CANONICAL_TAU:.2f}": {
                "tasks": {
                    str(task): {
                        "variants": {PRIMARY_WITNESS: {"mask": mask}}
                    }
                    for task in range(10)
                }
            }
        }
    }

    contrasts = _rowwise_contrasts(source, tau_payload)
    row = next(
        row
        for row in contrasts
        if row["task"] == 0
        and row["policy_a"] == "pi0.5"
        and row["policy_b"] == "SmolVLA"
    )
    assert row["bench"]["point_estimate"] == 0.0
    assert row["reference_reached_field"]["point_estimate"] == -0.0
    assert row["point_sign_opposition"] is True


def test_max_t_critical_value_is_monotone_in_family_size():
    rng = np.random.default_rng(20260717)
    studentized = rng.normal(size=(5_000, 12))
    critical_values = [
        max_t_critical_value(studentized[:, :family_size])
        for family_size in (1, 3, 6, 12)
    ]
    assert critical_values == sorted(critical_values)


def test_synthetic_only_largest_effect_survives_max_t_and_holm():
    rng = np.random.default_rng(314159)
    estimates = np.asarray([0.03, 0.10, 0.80])
    bootstrap = estimates + rng.normal(0.0, 0.20, size=(10_000, 3))
    inference = simultaneous_side_inference(estimates, bootstrap)

    survivors = np.logical_and(
        inference["simultaneous_excludes_zero"],
        inference["holm_significant"],
    )
    assert survivors.tolist() == [False, False, True]
