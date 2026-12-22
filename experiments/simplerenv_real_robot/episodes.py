#!/usr/bin/env python3
"""The episode list of the SimplerEnv real-robot-ordering experiment.

``build_episode_list()`` derives every episode deterministically from the
eight ranked translation cells in ``reference/field_geometry_candidates.json``
and the official 5x5 placement grid, with no simulator and no randomness. The
shipped ``episode_manifest.json.gz`` is its output; ``--check`` confirms that
the file still equals a fresh regeneration.

Every episode record carries these fields:

``endpoint``
    Stage of the experiment: ``m1_prime`` (the 2,100 parity episodes at the
    official placements, three can orientations), ``stage1_reference`` (the
    432 scripted-reference episodes at the six base placements and the eight
    translation cells, both official simulator frequencies), ``field`` (the
    1,344 candidate-policy episodes at the eight translation cells, standing
    can). The user-facing stage names are ``parity``, ``reference`` and
    ``field`` (see ``STAGES``).
``orientation``
    ``upright``, ``lr_switch`` or ``laid_vertically``; the standard score and
    all translated placements use ``upright``.
``canonical_cell_id``
    ``v0`` for an official placement, otherwise the translation cell.
``base_point_id``
    The official grid point (``x<i>_y<j>``) the placement is derived from.
``urdf_id``
    One of the four visual-matching robot URDFs (``None`` is the default).
``env_reset_seed``
    The simulator reset seed; it depends only on orientation and URDF so that
    corresponding placements across stages and policies share one reset.
``sim_freq``, ``control_freq``, ``max_episode_steps``
    The simulator frequency (513 Hz for RT-1, 501 Hz for Octo, both for the
    reference), the control frequency (3 Hz) and the episode horizon (80).
``policy_id``, ``policy_rng_seed``, ``checkpoint_id``
    The policy, its RNG seed (Octo runs three seeds) and its checkpoint.
``physical_state_id``
    SHA256 of the requested placement, orientation, URDF and reset seed; two
    episodes with the same value start from the same physical state.
``requested_x_decimal``, ``requested_y_decimal``
    The can placement passed to the simulator, as exact decimal strings.
``base_x_decimal``, ``base_y_decimal``, ``point_index``
    The official grid point the placement is translated from and its index
    within the cell.
``cell_class``, ``cell_role``
    ``official_support``, ``extrapolative`` or ``interstitial``; and whether
    the cell is ``primary`` (extrapolative), ``secondary`` (interstitial),
    ``parity_and_standard`` or ``reference_bench``.
``episode_id``
    SHA256 of the identifying fields; it also seeds Octo's per-episode RNG.

The top-level ``analysis_spec`` names the policies, seeds, endpoints, grid
points, cells, the published real-robot counts, and the bootstrap seeds and
replicate count that the analysis uses.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from common import (
    ContractError,
    MANIFEST_KEY_FIELDS,
    atomic_write_json,
    canonical_json_bytes,
    episode_key,
    sha256_bytes,
    sha256_json,
)


BASE_DIR = Path(__file__).resolve().parent
GEOMETRY_PATH = BASE_DIR / "reference" / "field_geometry_candidates.json"
EPISODE_LIST_PATH = BASE_DIR / "episode_manifest.json.gz"
SCHEMA_EPISODE_LIST = "simplerenv-real-robot-episode-list-v1"

# User-facing stage name -> endpoint label in the episode list.
STAGES = {
    "parity": "m1_prime",
    "reference": "stage1_reference",
    "field": "field",
}

URDF_IDS = (
    "None",
    "recolor_tabletop_1",
    "recolor_tabletop_2",
    "recolor_cabinet_1",
)
ORIENTATIONS = ("lr_switch", "upright", "laid_vertically")
STANDING_ORIENTATION = "upright"
POLICY_IDS = (
    "rt1_begin",
    "rt1_15pct",
    "rt1_converged",
    "rt1_x",
    "octo_base",
)
RT1_POLICIES = POLICY_IDS[:4]
REFERENCE_POLICY = "scripted_reference"
REFERENCE_SIM_FREQS = (501, 513)
POLICY_RNG_SEEDS = {
    "rt1_begin": (0,),
    "rt1_15pct": (0,),
    "rt1_converged": (0,),
    "rt1_x": (0,),
    "octo_base": (0, 2, 4),
    REFERENCE_POLICY: (0,),
}
POLICY_CONFIGS = {
    policy: {"control_freq": 3, "sim_freq": 513, "max_episode_steps": 80}
    for policy in RT1_POLICIES
}
POLICY_CONFIGS["octo_base"] = {
    "control_freq": 3,
    "sim_freq": 501,
    "max_episode_steps": 80,
}
POLICY_CONFIGS[REFERENCE_POLICY] = {
    "control_freq": 3,
    "sim_freq": 501,
    "max_episode_steps": 80,
}
CHECKPOINT_IDS = {
    "rt1_begin": "rt_1_tf_trained_for_000001120",
    "rt1_15pct": "rt_1_tf_trained_for_000058240",
    "rt1_converged": "rt_1_tf_trained_for_000400120",
    "rt1_x": "rt_1_x_tf_trained_for_002272480_step",
    "octo_base": "rail-berkeley/octo-base@39d6c88fdbbcf6f841481a7d732f68c612d04609",
    REFERENCE_POLICY: "scripted_reference@1fb8675",
}
PARITY_TARGETS = {
    "rt1_begin": {"aggregate": "0.027", "standing": "0.030"},
    "rt1_15pct": {"aggregate": "0.710", "standing": "0.480"},
    "rt1_converged": {"aggregate": "0.857", "standing": "0.710"},
    "rt1_x": {"aggregate": "0.567", "standing": "0.550"},
    "octo_base": {"aggregate": "0.170", "standing": "0.090"},
}
REAL_COUNTS = {
    "rt1_begin": [5, 25],
    "rt1_15pct": [20, 25],
    "rt1_converged": [18, 25],
    "rt1_x": [21, 25],
    "octo_base": [6, 25],
}
EXPECTED_CELL_ROWS = (
    ("kx_+011_ky_-001", "extrapolative", ("0.0790625", "-0.055")),
    ("kx_+000_ky_-001", "interstitial", ("0", "-0.055")),
    ("kx_+011_ky_+000", "extrapolative", ("0.0790625", "0")),
    ("kx_+011_ky_+001", "extrapolative", ("0.0790625", "0.055")),
    ("kx_-001_ky_-001", "interstitial", ("-0.0071875", "-0.055")),
    ("kx_-001_ky_+001", "interstitial", ("-0.0071875", "0.055")),
    ("kx_+010_ky_-001", "extrapolative", ("0.071875", "-0.055")),
    ("kx_+010_ky_+001", "extrapolative", ("0.071875", "0.055")),
)
PRIMARY_CELL_IDS = tuple(
    cell_id for cell_id, cell_class, _ in EXPECTED_CELL_ROWS
    if cell_class == "extrapolative"
)
INTERSTITIAL_CELL_IDS = tuple(
    cell_id for cell_id, cell_class, _ in EXPECTED_CELL_ROWS
    if cell_class == "interstitial"
)


def _require(condition: bool, message: str) -> None:
    """Raise explicitly so contract checks survive ``python -O``."""

    if not condition:
        raise ContractError(message)


def _decimal_text(value: Decimal | int | str) -> str:
    decimal = value if isinstance(value, Decimal) else Decimal(value)
    text = format(decimal, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        return "0"
    return text


def _load_geometry() -> dict[str, Any]:
    with GEOMETRY_PATH.open("r", encoding="utf-8") as handle:
        geometry = json.load(handle, parse_float=Decimal)

    ranked = geometry["ranked_validation_cells"]
    _require(len(ranked) >= 8, "geometry has fewer than eight ranked cells")
    for rank, (cell, expected) in enumerate(zip(ranked[:8], EXPECTED_CELL_ROWS), 1):
        expected_id, expected_class, expected_shift = expected
        actual_shift = tuple(_decimal_text(v) for v in cell["shift_vector_xy_m"])
        _require(
            cell["validation_rank"] == rank,
            f"cell {rank} validation-rank drift",
        )
        _require(cell["cell_id"] == expected_id, f"cell {rank} identity drift")
        _require(cell["class"] == expected_class, f"cell {rank} class drift")
        _require(actual_shift == expected_shift, f"cell {rank} shift drift")
        _require(cell["tainted"] is False, f"cell {rank} is tainted")
        _require(len(cell["points"]) == 6, f"cell {rank} point-count drift")
        _require(
            [p["point_index"] for p in cell["points"]] == list(range(6)),
            f"cell {rank} point-order drift",
        )
    return geometry


def _point_id(x_index: int, y_index: int) -> str:
    return f"x{x_index}_y{y_index}"


def reset_seed(orientation: str, urdf_id: str) -> int:
    """Derive the environment seed solely from non-policy stratum fields.

    Deliberately omitting endpoint, cell, point, requested XY, policy, and
    policy RNG makes corresponding standard/B0/translated/reference resets,
    including cross-cell duplicate XY appearances, share one reset stream.
    """

    digest = sha256_json(["env-reset-v1", orientation, urdf_id])
    return int(digest[:8], 16) & 0x7FFFFFFF


def physical_state_id(
    requested_x_decimal: str,
    requested_y_decimal: str,
    orientation: str,
    urdf_id: str,
    env_reset_seed: int,
) -> str:
    payload = [
        requested_x_decimal,
        requested_y_decimal,
        orientation,
        urdf_id,
        env_reset_seed,
    ]
    # The physical-state identity is the complete lowercase SHA256 of the
    # canonical array.
    return sha256_bytes(canonical_json_bytes(payload))


def _episode(
    *,
    endpoint: str,
    orientation: str,
    canonical_cell_id: str,
    base_point_id: str,
    urdf_id: str,
    policy_id: str,
    policy_rng_seed: int,
    requested_xy: tuple[str, str],
    base_xy: tuple[str, str],
    point_index: int,
    cell_class: str,
    cell_role: str,
    sim_freq: int | None = None,
) -> dict[str, Any]:
    env_seed = reset_seed(orientation, urdf_id)
    requested_x, requested_y = requested_xy
    record: dict[str, Any] = {
        "endpoint": endpoint,
        "orientation": orientation,
        "canonical_cell_id": canonical_cell_id,
        "base_point_id": base_point_id,
        "urdf_id": urdf_id,
        "env_reset_seed": env_seed,
        "policy_id": policy_id,
        "policy_rng_seed": int(policy_rng_seed),
        "physical_state_id": physical_state_id(
            requested_x, requested_y, orientation, urdf_id, env_seed
        ),
        "requested_x_decimal": requested_x,
        "requested_y_decimal": requested_y,
        "base_x_decimal": base_xy[0],
        "base_y_decimal": base_xy[1],
        "point_index": int(point_index),
        "cell_class": cell_class,
        "cell_role": cell_role,
        "checkpoint_id": CHECKPOINT_IDS[policy_id],
        **POLICY_CONFIGS[policy_id],
    }
    if sim_freq is not None:
        record["sim_freq"] = int(sim_freq)
    key_array = [record[field] for field in MANIFEST_KEY_FIELDS]
    record["episode_id"] = sha256_json(["episode-v1", *key_array])
    return record


def _geometry_cells(geometry: dict[str, Any]) -> list[dict[str, Any]]:
    return geometry["ranked_validation_cells"][:8]


def _official_points(
    geometry: dict[str, Any],
) -> list[tuple[str, tuple[str, str], int, int]]:
    support = geometry["config"]["official_support"]
    xs = [_decimal_text(value) for value in support["x_m"]]
    ys = [_decimal_text(value) for value in support["y_m"]]
    _require(
        xs == ["-0.35", "-0.2925", "-0.235", "-0.1775", "-0.12"],
        "official support x coordinates drifted",
    )
    _require(
        ys == ["-0.02", "0.09", "0.2", "0.31", "0.42"],
        "official support y coordinates drifted",
    )
    return [
        (_point_id(xi, yi), (x, y), xi, yi)
        for xi, x in enumerate(xs)
        for yi, y in enumerate(ys)
    ]


def _field_points(
    cell: dict[str, Any],
) -> list[tuple[str, tuple[str, str], tuple[str, str], int]]:
    output = []
    for point in cell["points"]:
        point_index = int(point["point_index"])
        x_index = 3 if point_index < 3 else 4
        y_index = 1 + (point_index % 3)
        base_xy = tuple(_decimal_text(v) for v in point["base_xy_m"])
        requested_xy = tuple(_decimal_text(v) for v in point["requested_xy_m"])
        output.append(
            (_point_id(x_index, y_index), base_xy, requested_xy, point_index)
        )
    return output


def _iter_policy_seeds(policy_ids: Iterable[str]) -> Iterable[tuple[str, int]]:
    for policy_id in policy_ids:
        for policy_seed in POLICY_RNG_SEEDS[policy_id]:
            yield policy_id, policy_seed


def build_manifest() -> dict[str, Any]:
    geometry = _load_geometry()
    official_points = _official_points(geometry)
    cells = _geometry_cells(geometry)
    episodes: list[dict[str, Any]] = []

    # Parity at the official placements.  Standing episodes are the upright subset.
    for policy_id, policy_seed in _iter_policy_seeds(POLICY_IDS):
        for urdf_id in URDF_IDS:
            for orientation in ORIENTATIONS:
                for point_index, (base_id, xy, _xi, _yi) in enumerate(
                    official_points
                ):
                    episodes.append(
                        _episode(
                            endpoint="m1_prime",
                            orientation=orientation,
                            canonical_cell_id="v0",
                            base_point_id=base_id,
                            urdf_id=urdf_id,
                            policy_id=policy_id,
                            policy_rng_seed=policy_seed,
                            requested_xy=xy,
                            base_xy=xy,
                            point_index=point_index,
                            cell_class="official_support",
                            cell_role="parity_and_standard",
                        )
                    )

    # Reference: BOTH official simulator frequencies, each with the same B0
    # bench plus all eight translated cells.  Frequency is part of the episode
    # key, but deliberately not the reset derivation.
    for sim_freq in REFERENCE_SIM_FREQS:
        for urdf_id in URDF_IDS:
            for cell_id, cell_class, role, points in [
                (
                    "v0",
                    "official_support",
                    "reference_bench",
                    [
                        item
                        for item in official_points
                        if item[2] in (3, 4) and item[3] in (1, 2, 3)
                    ],
                ),
                *[
                    (
                        cell["cell_id"],
                        cell["class"],
                        (
                            "primary"
                            if cell["cell_id"] in PRIMARY_CELL_IDS
                            else "secondary"
                        ),
                        _field_points(cell),
                    )
                    for cell in cells
                ],
            ]:
                if cell_id == "v0":
                    normalized_points = [
                        (base_id, xy, xy, index)
                        for index, (base_id, xy, _xi, _yi) in enumerate(points)
                    ]
                else:
                    normalized_points = points
                for (
                    base_id,
                    base_xy,
                    requested_xy,
                    point_index,
                ) in normalized_points:
                    episodes.append(
                        _episode(
                            endpoint="stage1_reference",
                            orientation=STANDING_ORIENTATION,
                            canonical_cell_id=cell_id,
                            base_point_id=base_id,
                            urdf_id=urdf_id,
                            policy_id=REFERENCE_POLICY,
                            policy_rng_seed=0,
                            requested_xy=requested_xy,
                            base_xy=base_xy,
                            point_index=point_index,
                            cell_class=cell_class,
                            cell_role=role,
                            sim_freq=sim_freq,
                        )
                    )

    # Candidate field: all eight canonical cells, standing only.  This block
    # is serialized last, after the reference episodes.
    for policy_id, policy_seed in _iter_policy_seeds(POLICY_IDS):
        for urdf_id in URDF_IDS:
            for cell in cells:
                role = (
                    "primary"
                    if cell["cell_id"] in PRIMARY_CELL_IDS
                    else "secondary"
                )
                for (
                    base_id,
                    base_xy,
                    requested_xy,
                    point_index,
                ) in _field_points(cell):
                    episodes.append(
                        _episode(
                            endpoint="field",
                            orientation=STANDING_ORIENTATION,
                            canonical_cell_id=cell["cell_id"],
                            base_point_id=base_id,
                            urdf_id=urdf_id,
                            policy_id=policy_id,
                            policy_rng_seed=policy_seed,
                            requested_xy=requested_xy,
                            base_xy=base_xy,
                            point_index=point_index,
                            cell_class=cell["class"],
                            cell_role=role,
                        )
                    )

    cell_metadata = [
        {
            "validation_rank": int(cell["validation_rank"]),
            "cell_id": cell["cell_id"],
            "class": cell["class"],
            "role": (
                "primary" if cell["cell_id"] in PRIMARY_CELL_IDS else "secondary"
            ),
            "shift_vector_xy_decimal": [
                _decimal_text(v) for v in cell["shift_vector_xy_m"]
            ],
            "point_ids": [
                item[0] for item in _field_points(cell)
            ],
            "requested_xy_decimal": [
                list(item[2]) for item in _field_points(cell)
            ],
        }
        for cell in cells
    ]

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_EPISODE_LIST,
        "seed_derivation": {
            "algorithm": "sha256-json-prefix31-v1",
            "inputs": ["orientation", "urdf_id"],
            "excluded_policy_fields": ["policy_id", "policy_rng_seed"],
            "excluded_pairing_fields": [
                "endpoint",
                "canonical_cell_id",
                "base_point_id",
                "sim_freq",
                "requested_x_decimal",
                "requested_y_decimal",
            ],
            "rationale": (
                "one reset stream per orientation/URDF stratum guarantees "
                "policy, B0/translated/reference, and duplicate-XY sharing"
                "; the 501/513 reference arms share physical initial state"
            ),
        },
        "physical_state_id_derivation": {
            "algorithm": "sha256-rfc8785-array-full64",
            "array_fields": [
                "requested_x_decimal",
                "requested_y_decimal",
                "orientation",
                "urdf_id",
                "env_reset_seed",
            ],
        },
        "serialized_orders": {
            "urdf_ids": list(URDF_IDS),
            "orientations": list(ORIENTATIONS),
            "policy_ids": list(POLICY_IDS),
            "canonical_cell_ids": [cell["cell_id"] for cell in cells],
        },
        "counts": {
            "m1_prime": 2100,
            "field": 1344,
            "stage1_reference": 432,
            "stage1_reference_per_frequency": 216,
            "total": 3876,
            "m1_prime_standing_subset": 700,
            "field_primary_appearances_per_stratum": 30,
            "field_primary_unique_positions_per_stratum": 22,
            "field_primary_duplicate_positions_per_stratum": 8,
        },
        "analysis_spec": {
            "policy_ids": list(POLICY_IDS),
            "rt1_policy_ids": list(RT1_POLICIES),
            "reference_policy_id": REFERENCE_POLICY,
            "policy_rng_seeds": {
                key: list(value) for key, value in POLICY_RNG_SEEDS.items()
            },
            "policy_configs": POLICY_CONFIGS,
            "checkpoint_ids": CHECKPOINT_IDS,
            "urdf_ids": list(URDF_IDS),
            "orientations": list(ORIENTATIONS),
            "standing_orientation": STANDING_ORIENTATION,
            "standard_endpoint": "m1_prime",
            "field_endpoint": "field",
            "reference_endpoint": "stage1_reference",
            "reference_sim_freqs": list(REFERENCE_SIM_FREQS),
            "official_point_ids": [item[0] for item in official_points],
            "b0_point_ids": [
                item[0]
                for item in official_points
                if item[2] in (3, 4) and item[3] in (1, 2, 3)
            ],
            "cells": cell_metadata,
            "primary_cell_ids": list(PRIMARY_CELL_IDS),
            "interstitial_cell_ids": list(INTERSTITIAL_CELL_IDS),
            "parity_targets": PARITY_TARGETS,
            "real_counts": REAL_COUNTS,
            "beta_draw_seed": 20260722,
            "bootstrap_seed": 20260723,
            "n_replicates": 100000,
            "simultaneous_interval_family_size": 20,
        },
        "episodes": episodes,
    }
    _assert_contract(manifest)
    return manifest


def build_episode_list() -> dict[str, Any]:
    return build_manifest()


def _assert_contract(manifest: dict[str, Any]) -> None:
    episodes = manifest["episodes"]
    counts = Counter(ep["endpoint"] for ep in episodes)
    _require(
        counts
        == {
            "m1_prime": 2100,
            "stage1_reference": 432,
            "field": 1344,
        },
        f"endpoint-count drift: {dict(counts)}",
    )
    _require(len(episodes) == 3876, f"total episode-count drift: {len(episodes)}")
    endpoint_runs = [
        endpoint
        for index, endpoint in enumerate(ep["endpoint"] for ep in episodes)
        if index == 0 or endpoint != episodes[index - 1]["endpoint"]
    ]
    _require(
        endpoint_runs == ["m1_prime", "stage1_reference", "field"],
        f"serialized stage order drift: {endpoint_runs}",
    )
    keys = [episode_key(ep) for ep in episodes]
    _require(len(set(keys)) == len(keys), "duplicate manifest episode key")
    _require(
        len({ep["episode_id"] for ep in episodes}) == len(episodes),
        "duplicate manifest episode_id",
    )

    standing = [
        ep
        for ep in episodes
        if ep["endpoint"] == "m1_prime"
        and ep["orientation"] == STANDING_ORIENTATION
    ]
    _require(len(standing) == 700, f"standing-subset drift: {len(standing)}")

    primary_cells = set(PRIMARY_CELL_IDS)
    geometry_appearances = [
        ep
        for ep in episodes
        if ep["endpoint"] == "field"
        and ep["policy_id"] == "rt1_begin"
        and ep["policy_rng_seed"] == 0
        and ep["orientation"] == STANDING_ORIENTATION
        and ep["urdf_id"] == "None"
        and ep["canonical_cell_id"] in primary_cells
    ]
    _require(
        len(geometry_appearances) == 30,
        f"primary appearance-count drift: {len(geometry_appearances)}",
    )
    xy_counts = Counter(
        (ep["requested_x_decimal"], ep["requested_y_decimal"])
        for ep in geometry_appearances
    )
    _require(len(xy_counts) == 22, f"unique-position drift: {len(xy_counts)}")
    _require(
        sorted(xy_counts.values()).count(2) == 8,
        "duplicate-position count drift",
    )
    _require(set(xy_counts.values()) == {1, 2}, "position multiplicity drift")
    physical_counts = Counter(ep["physical_state_id"] for ep in geometry_appearances)
    _require(
        sorted(physical_counts.values()) == sorted(xy_counts.values()),
        "physical-state multiplicities do not match requested XY",
    )

    # Repeat the duplicate structure for every candidate policy-seed/URDF
    # stratum, and prove reset sharing across policies and reference episodes.
    strata: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        if (
            ep["endpoint"] == "field"
            and ep["canonical_cell_id"] in primary_cells
        ):
            strata[(ep["policy_id"], ep["policy_rng_seed"], ep["urdf_id"])].append(ep)
    _require(len(strata) == 7 * 4, f"field stratum-count drift: {len(strata)}")
    for stratum_key, stratum in strata.items():
        _require(
            len(stratum) == 30,
            f"field stratum {stratum_key!r} appearance-count drift",
        )
        counts_by_id = Counter(ep["physical_state_id"] for ep in stratum)
        _require(
            len(counts_by_id) == 22,
            f"field stratum {stratum_key!r} unique-state drift",
        )
        _require(
            sum(value == 2 for value in counts_by_id.values()) == 8,
            f"field stratum {stratum_key!r} duplicate-state drift",
        )

    resets_by_nonpolicy_physical: dict[
        tuple[str, str, str, str], set[int]
    ] = defaultdict(set)
    for ep in episodes:
        resets_by_nonpolicy_physical[
            (
                ep["requested_x_decimal"],
                ep["requested_y_decimal"],
                ep["orientation"],
                ep["urdf_id"],
            )
        ].add(ep["env_reset_seed"])
    _require(
        all(len(seeds) == 1 for seeds in resets_by_nonpolicy_physical.values()),
        "reset seeds are not shared by non-policy physical state",
    )

    reference_rows = [
        ep for ep in episodes if ep["endpoint"] == "stage1_reference"
    ]
    _require(
        Counter(ep["sim_freq"] for ep in reference_rows)
        == {501: 216, 513: 216},
        "dual-frequency reference count drift",
    )
    reference_arms: dict[
        tuple[str, str, str, str], dict[int, dict[str, Any]]
    ] = defaultdict(dict)
    for ep in reference_rows:
        arm_key = (
            ep["canonical_cell_id"],
            ep["base_point_id"],
            ep["urdf_id"],
            ep["orientation"],
        )
        reference_arms[arm_key][ep["sim_freq"]] = ep
    _require(
        all(set(arms) == set(REFERENCE_SIM_FREQS) for arms in reference_arms.values()),
        "reference frequency pairing is incomplete",
    )
    for arm_key, arms in reference_arms.items():
        _require(
            arms[501]["env_reset_seed"] == arms[513]["env_reset_seed"],
            f"reference reset seed differs by frequency: {arm_key!r}",
        )
        _require(
            arms[501]["physical_state_id"] == arms[513]["physical_state_id"],
            f"reference physical state differs by frequency: {arm_key!r}",
        )

    for ep in episodes:
        _require(
            len(ep["physical_state_id"]) == 64
            and ep["physical_state_id"]
            == physical_state_id(
                ep["requested_x_decimal"],
                ep["requested_y_decimal"],
                ep["orientation"],
                ep["urdf_id"],
                ep["env_reset_seed"],
            ),
            f"physical-state identity drift for {ep['episode_id']}",
        )
        _require(
            (
                ep["sim_freq"] in REFERENCE_SIM_FREQS
                if ep["policy_id"] == REFERENCE_POLICY
                else ep["sim_freq"]
                == (513 if ep["policy_id"] in RT1_POLICIES else 501)
            ),
            f"sim-freq drift for {ep['episode_id']}",
        )
        _require(
            ep["control_freq"] == 3,
            f"control-freq drift for {ep['episode_id']}",
        )
        _require(
            ep["max_episode_steps"] == 80,
            f"max-step drift for {ep['episode_id']}",
        )
        _require(
            ep["policy_rng_seed"] in POLICY_RNG_SEEDS[ep["policy_id"]],
            f"policy RNG seed drift for {ep['episode_id']}",
        )


def load_episode_list(path: Path = EPISODE_LIST_PATH) -> dict[str, Any]:
    """Read the episode list from a ``.json`` or ``.json.gz`` file."""

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ContractError("episode list root must be an object")
    episodes = payload.get("episodes")
    if not isinstance(episodes, list):
        raise ContractError("episode list lacks an episodes array")
    ids = [episode.get("episode_id") for episode in episodes]
    if any(not isinstance(value, str) or not value for value in ids):
        raise ContractError("episode list contains an invalid episode_id")
    if len(set(ids)) != len(ids):
        raise ContractError("episode list contains duplicate episode IDs")
    if not isinstance(payload.get("analysis_spec"), dict):
        raise ContractError("episode list lacks analysis_spec")
    return payload


def episodes_for_stage(
    episodes: Iterable[dict[str, Any]], stage: str
) -> list[dict[str, Any]]:
    """Return the episodes of one stage (``parity``, ``reference``, ``field``) or of ``all``."""

    if stage == "all":
        return list(episodes)
    try:
        endpoint = STAGES[stage]
    except KeyError as exc:
        raise ContractError(
            f"unknown stage {stage!r}; expected one of {sorted(STAGES)} or 'all'"
        ) from exc
    return [episode for episode in episodes if episode["endpoint"] == endpoint]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=EPISODE_LIST_PATH,
        help="where to write the episode list (.json or .json.gz)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate in memory and compare with --output instead of writing",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = build_manifest()
    if args.check:
        shipped = load_episode_list(args.output)
        if shipped != manifest:
            print(f"EPISODE_LIST_MISMATCH path={args.output.resolve()}")
            return 1
        print(
            "EPISODE_LIST_CHECK_OK "
            f"episodes={len(manifest['episodes'])} path={args.output.resolve()}"
        )
        return 0
    if str(args.output).endswith(".gz"):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.output, "wt", encoding="utf-8") as handle:
            json.dump(manifest, handle, sort_keys=True, indent=2)
            handle.write("\n")
    else:
        atomic_write_json(args.output, manifest)
    print(
        "EPISODE_LIST_WRITE_OK "
        f"episodes={len(manifest['episodes'])} path={args.output.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
