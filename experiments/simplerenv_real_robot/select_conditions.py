#!/usr/bin/env python3
"""Reference-selected placements from the scripted-reference episodes.

A translation cell is reference-selected when the scripted controller, which
reads the simulator state, succeeds on at least 5 of the 6 placements of the
cell for every robot URDF and at both official simulator frequencies (501 Hz
and 513 Hz). The extrapolative cells that pass are the cells on which the
reference-selected success of the candidate policies is computed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from common import ContractError, atomic_write_json, load_json_strict
from episodes import EPISODE_LIST_PATH, load_episode_list


def select_reference_cells(
    records: Sequence[Mapping[str, Any]],
    analysis_spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the reference-selection rule to the scripted-reference records.

    A cell is reached when the scripted controller succeeds on at least 5 of
    its 6 placements for every URDF at both simulator frequencies.
    """

    reference_policy = analysis_spec["reference_policy_id"]
    reference_endpoint = analysis_spec["reference_endpoint"]
    urdf_ids = list(analysis_spec["urdf_ids"])
    frequencies = [
        int(value) for value in analysis_spec["reference_sim_freqs"]
    ]
    if frequencies != [501, 513]:
        raise ContractError(
            f"reference simulator-frequency order drift: {frequencies}"
        )
    b0_ids = set(analysis_spec["b0_point_ids"])
    cells = {
        cell["cell_id"]: cell
        for cell in analysis_spec["cells"]
    }
    rows = [
        record
        for record in records
        if record["endpoint"] == reference_endpoint
        and record["policy_id"] == reference_policy
    ]
    details: list[dict[str, Any]] = []
    frequency_sensitive_cells: list[str] = []
    for cell_id, metadata in cells.items():
        arm_numerators: list[dict[str, Any]] = []
        reached_by_frequency: dict[str, bool] = {}
        for frequency in frequencies:
            frequency_passes = []
            for urdf_id in urdf_ids:
                arm_rows = [
                    record
                    for record in rows
                    if record["canonical_cell_id"] == cell_id
                    and record["urdf_id"] == urdf_id
                    and int(record["sim_freq"]) == frequency
                ]
                if (
                    len(arm_rows) != 6
                    or {record["base_point_id"] for record in arm_rows}
                    != b0_ids
                ):
                    raise ContractError(
                        "reference cell/URDF/frequency is not complete: "
                        f"{cell_id}/{urdf_id}/{frequency}"
                    )
                numerator = sum(
                    int(record["success"]) for record in arm_rows
                )
                arm_numerators.append(
                    {
                        "urdf_id": urdf_id,
                        "sim_freq": frequency,
                        "task_successes": numerator,
                        "trials": 6,
                        "pass_at_least_5_of_6": numerator >= 5,
                    }
                )
                frequency_passes.append(numerator >= 5)
            reached_by_frequency[str(frequency)] = all(frequency_passes)
        if len(arm_numerators) != len(urdf_ids) * len(frequencies):
            raise ContractError(
                f"reference cell does not carry eight arms: {cell_id}"
            )
        reached = all(reached_by_frequency.values())
        frequency_sensitive = (
            len(set(reached_by_frequency.values())) > 1
        )
        if frequency_sensitive:
            frequency_sensitive_cells.append(cell_id)
        details.append(
            {
                "cell_id": cell_id,
                "class": metadata["class"],
                "role": metadata["role"],
                "success_numerators_by_urdf_and_frequency": arm_numerators,
                "reached_by_frequency": reached_by_frequency,
                "denominator_per_urdf_frequency_arm": 6,
                "reach_metric": "task_success",
                "reached": reached,
                "mask_frequency_sensitive": frequency_sensitive,
            }
        )
    reached_primary = [
        item["cell_id"]
        for item in details
        if item["class"] == "extrapolative" and item["reached"]
    ]
    reached_interstitial = [
        item["cell_id"]
        for item in details
        if item["class"] == "interstitial" and item["reached"]
    ]
    return {
        "reach_rule": (
            "AND_FREQUENCY_AND_URDF_TASK_SUCCESS_AT_LEAST_5_OF_6"
        ),
        "reference_sim_freqs": frequencies,
        "required_episode_keys_per_cell": (
            len(b0_ids) * len(urdf_ids) * len(frequencies)
        ),
        "details": details,
        "reached_primary_cell_ids": reached_primary,
        "reached_interstitial_cell_ids": reached_interstitial,
        "N_EXTRAPOLATIVE_REACHED": len(reached_primary),
        "N_INTERSTITIAL_REACHED": len(reached_interstitial),
        "mask_frequency_sensitive": bool(frequency_sensitive_cells),
        "mask_frequency_sensitive_cell_ids": frequency_sensitive_cells,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=Path, default=EPISODE_LIST_PATH)
    parser.add_argument("--parsed", type=Path, required=True, help="output of parse_results.py")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = load_episode_list(args.episodes)
        parsed = load_json_strict(args.parsed)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("records"), list):
            raise ContractError("parsed artifact must be an object with a records list")
        selection = select_reference_cells(parsed["records"], manifest["analysis_spec"])
        atomic_write_json(args.output, selection)
    except (ContractError, OSError, ValueError) as exc:
        print(f"SELECTION_ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    for detail in selection["details"]:
        counts = " ".join(
            f"{arm['urdf_id']}@{arm['sim_freq']}={arm['task_successes']}/{arm['trials']}"
            for arm in detail["success_numerators_by_urdf_and_frequency"]
        )
        print(
            f"CELL {detail['cell_id']} class={detail['class']} "
            f"selected={int(detail['reached'])} {counts}"
        )
    print(
        "REFERENCE_SELECTED extrapolative="
        + ",".join(selection["reached_primary_cell_ids"])
        + " interstitial="
        + ",".join(selection["reached_interstitial_cell_ids"])
        + f" output={args.output.resolve()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
