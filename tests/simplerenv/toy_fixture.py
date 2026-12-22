"""A tiny synthetic episode list and outcome records for the offline tests.

Two candidate policies, six placements, two translation cells, one URDF, and a
reference policy at both simulator frequencies. Every cell/URDF/frequency arm
has the six B0 placements, so the fixed at-least-5-of-6 selection rule is
exercised as in the real episode list.
"""

from __future__ import annotations

from typing import Any

from common import sha256_json


TOY_POLICIES = ("toy_a", "toy_b")
TOY_POINTS = ("p0", "p1", "p2", "p3", "p4", "p5")
TOY_CELLS = ("cell_left", "cell_right")
TOY_URDF = "None"


def _episode(
    *,
    endpoint: str,
    policy_id: str,
    cell_id: str,
    point_id: str,
    role: str,
    cell_class: str,
    sim_freq: int = 501,
) -> dict[str, Any]:
    point_index = TOY_POINTS.index(point_id)
    cell_offset = {"v0": 0, "cell_left": 10, "cell_right": 20}[cell_id]
    x_value = str(point_index + cell_offset)
    key = [
        endpoint,
        "upright",
        cell_id,
        point_id,
        TOY_URDF,
        123,
        sim_freq,
        policy_id,
        0,
    ]
    return {
        "endpoint": endpoint,
        "orientation": "upright",
        "canonical_cell_id": cell_id,
        "base_point_id": point_id,
        "urdf_id": TOY_URDF,
        "env_reset_seed": 123,
        "policy_id": policy_id,
        "policy_rng_seed": 0,
        "physical_state_id": sha256_json(
            [x_value, "0", "upright", TOY_URDF, 123]
        ),
        "requested_x_decimal": x_value,
        "requested_y_decimal": "0",
        "base_x_decimal": str(point_index),
        "base_y_decimal": "0",
        "point_index": point_index,
        "cell_class": cell_class,
        "cell_role": role,
        "checkpoint_id": f"{policy_id}@toy",
        "control_freq": 3,
        "sim_freq": sim_freq,
        "max_episode_steps": 80,
        "episode_id": sha256_json(["toy-episode", *key]),
    }


def build_toy_episode_list() -> dict[str, Any]:
    episodes = []
    for policy_id in TOY_POLICIES:
        for point_id in TOY_POINTS:
            episodes.append(
                _episode(
                    endpoint="toy_standard",
                    policy_id=policy_id,
                    cell_id="v0",
                    point_id=point_id,
                    role="parity_and_standard",
                    cell_class="official_support",
                )
            )
    for policy_id in TOY_POLICIES:
        for cell_id in TOY_CELLS:
            for point_id in TOY_POINTS:
                episodes.append(
                    _episode(
                        endpoint="toy_field",
                        policy_id=policy_id,
                        cell_id=cell_id,
                        point_id=point_id,
                        role="primary",
                        cell_class="extrapolative",
                    )
                )
    for sim_freq in (501, 513):
        for cell_id, role, cell_class in (
            ("v0", "reference_bench", "official_support"),
            ("cell_left", "primary", "extrapolative"),
            ("cell_right", "primary", "extrapolative"),
        ):
            for point_id in TOY_POINTS:
                episodes.append(
                    _episode(
                        endpoint="toy_reference",
                        policy_id="toy_reference",
                        cell_id=cell_id,
                        point_id=point_id,
                        role=role,
                        cell_class=cell_class,
                        sim_freq=sim_freq,
                    )
                )
    return {
        "schema_version": "synthetic-episode-list-v1",
        "analysis_spec": {
            "policy_ids": list(TOY_POLICIES),
            "reference_policy_id": "toy_reference",
            "policy_rng_seeds": {
                "toy_a": [0],
                "toy_b": [0],
                "toy_reference": [0],
            },
            "urdf_ids": [TOY_URDF],
            "orientations": ["upright"],
            "standing_orientation": "upright",
            "standard_endpoint": "toy_standard",
            "field_endpoint": "toy_field",
            "reference_endpoint": "toy_reference",
            "reference_sim_freqs": [501, 513],
            "official_point_ids": list(TOY_POINTS),
            "b0_point_ids": list(TOY_POINTS),
            "cells": [
                {
                    "cell_id": cell_id,
                    "class": "extrapolative",
                    "role": "primary",
                }
                for cell_id in TOY_CELLS
            ],
            "primary_cell_ids": list(TOY_CELLS),
            "interstitial_cell_ids": [],
            "parity_targets": {
                "toy_a": {"aggregate": "0.500", "standing": "0.500"},
                "toy_b": {"aggregate": "1.000", "standing": "1.000"},
            },
            "real_counts": {"toy_a": [1, 2], "toy_b": [2, 2]},
            "beta_draw_seed": 20260722,
            "bootstrap_seed": 20260723,
            "n_replicates": 256,
            "simultaneous_interval_family_size": 2,
        },
        "episodes": episodes,
    }


def toy_success(episode: dict[str, Any]) -> bool:
    """The deterministic outcome rule of the fixture.

    The reference succeeds everywhere. At the standard placements toy_b always
    succeeds and toy_a on the first three placements. In the field toy_a
    always succeeds and toy_b only in cell_right.
    """

    if episode["policy_id"] == "toy_reference":
        return True
    if episode["endpoint"] == "toy_standard":
        return (
            episode["policy_id"] == "toy_b"
            or TOY_POINTS.index(episode["base_point_id"]) < 3
        )
    return (
        episode["policy_id"] == "toy_a"
        or episode["canonical_cell_id"] == "cell_right"
    )


def build_toy_results(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """One plain outcome record per episode, as run_episodes.py writes them."""

    return [
        {
            **episode,
            "grasp": toy_success(episode),
            "lift": toy_success(episode),
            "success": toy_success(episode),
            "steps": 1,
            "wall_time_seconds": 1.0,
        }
        for episode in manifest["episodes"]
    ]
