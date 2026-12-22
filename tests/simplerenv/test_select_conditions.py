from __future__ import annotations

import pytest

from common import ContractError
from select_conditions import select_reference_cells
from toy_fixture import build_toy_episode_list, build_toy_results


def test_selection_uses_task_success_not_lift() -> None:
    manifest = build_toy_episode_list()
    records = build_toy_results(manifest)
    target_rows = [
        row
        for row in records
        if row["endpoint"] == "toy_reference"
        and row["canonical_cell_id"] == "cell_left"
        and row["sim_freq"] == 501
    ]
    assert len(target_rows) == 6
    for row in target_rows[:2]:
        row["success"] = False
        row["lift"] = True
        row["grasp"] = True
    selection = select_reference_cells(records, manifest["analysis_spec"])
    details = {row["cell_id"]: row for row in selection["details"]}
    numerators = details["cell_left"]["success_numerators_by_urdf_and_frequency"]
    assert next(
        item["task_successes"]
        for item in numerators
        if item["urdf_id"] == "None" and item["sim_freq"] == 501
    ) == 4
    assert details["cell_left"]["reached"] is False
    assert details["cell_left"]["mask_frequency_sensitive"] is True
    assert selection["mask_frequency_sensitive"] is True
    assert selection["reached_primary_cell_ids"] == ["cell_right"]
    assert selection["N_EXTRAPOLATIVE_REACHED"] == 1
    assert selection["reach_rule"] == "AND_FREQUENCY_AND_URDF_TASK_SUCCESS_AT_LEAST_5_OF_6"
    assert selection["required_episode_keys_per_cell"] == 12


def test_five_of_six_is_the_boundary() -> None:
    manifest = build_toy_episode_list()
    records = build_toy_results(manifest)
    right_rows = [
        row
        for row in records
        if row["endpoint"] == "toy_reference"
        and row["canonical_cell_id"] == "cell_right"
        and row["sim_freq"] == 513
    ]
    right_rows[0]["success"] = False
    selection = select_reference_cells(records, manifest["analysis_spec"])
    assert selection["reached_primary_cell_ids"] == ["cell_left", "cell_right"]


def test_incomplete_six_point_arm_raises_contract_error() -> None:
    manifest = build_toy_episode_list()
    records = [
        row
        for row in build_toy_results(manifest)
        if not (
            row["endpoint"] == "toy_reference"
            and row["canonical_cell_id"] == "cell_left"
            and row["base_point_id"] == "p5"
            and row["sim_freq"] == 501
        )
    ]
    with pytest.raises(
        ContractError,
        match="reference cell/URDF/frequency is not complete",
    ):
        select_reference_cells(records, manifest["analysis_spec"])
