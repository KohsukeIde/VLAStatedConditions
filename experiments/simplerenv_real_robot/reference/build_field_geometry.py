#!/usr/bin/env python3
"""Build the deterministic translation-cell geometry of the SimplerEnv real-robot-ordering experiment.

This file is intentionally offline and standard-library-only.  It never
imports SimplerEnv, samples randomness, or records wall-clock metadata.  The
generated JSON is therefore byte-stable for a fixed configuration.
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Sequence


SCHEMA_VERSION = "field-geometry-candidates-v1"
DX = 0.0575
DY = 0.11
OFFICIAL_X = tuple(round(-0.35 + index * DX, 12) for index in range(5))
OFFICIAL_Y = tuple(round(-0.02 + index * DY, 12) for index in range(5))
OFFICIAL_BBOX = (-0.35, -0.12, -0.02, 0.42)
ROBOT_BASE_XY = (0.35, 0.20)
REACH_DOMAIN = (-0.19, -0.04, -0.05, 0.45)
FRUSTUM_Y_WINDOW = (OFFICIAL_BBOX[2], OFFICIAL_BBOX[3])

# Paired interior-row base sub-grid adopted after the reset-only frustum probe.
BASE_X = (OFFICIAL_X[3], OFFICIAL_X[4])
BASE_Y = (OFFICIAL_Y[1], OFFICIAL_Y[2], OFFICIAL_Y[3])
BASE_POINTS = tuple((x, y) for x in BASE_X for y in BASE_Y)

TAINTED_SHIFT_VECTORS = ((0.235, 0.0), (0.0625, 0.44), (-0.24, 0.0))
TAINTED_POSITIONS = tuple(
    (x, y)
    for x in (-0.115, -0.0575)
    for y in (-0.02, 0.20, 0.42)
)
TAINT_RADIUS_NORMALIZED = 0.25
DEFAULT_INTERSTITIAL_FLOOR = 0.45
DEFAULT_LATTICE_DIVISOR_X = 8
DEFAULT_LATTICE_DIVISOR_Y = 2
EPSILON = 1e-10


def rounded(value: float) -> float:
    """Normalize harmless binary-float noise before serialization."""

    value = round(float(value), 12)
    return 0.0 if value == -0.0 else value


def distance_to_official_grid(point: Sequence[float]) -> float:
    """Return the anisotropic normalized distance d_C for one xy point."""

    x, y = float(point[0]), float(point[1])
    return min(
        math.hypot((x - official_x) / DX, (y - official_y) / DY)
        for official_x, official_y in product(OFFICIAL_X, OFFICIAL_Y)
    )


def normalized_distance(first: Sequence[float], second: Sequence[float]) -> float:
    return math.hypot(
        (float(first[0]) - float(second[0])) / DX,
        (float(first[1]) - float(second[1])) / DY,
    )


def point_in_box(point: Sequence[float], box: Sequence[float]) -> bool:
    x, y = float(point[0]), float(point[1])
    xmin, xmax, ymin, ymax = (float(value) for value in box)
    return (
        xmin - EPSILON <= x <= xmax + EPSILON
        and ymin - EPSILON <= y <= ymax + EPSILON
    )


def shifted_points(shift: Sequence[float]) -> tuple[tuple[float, float], ...]:
    shift_x, shift_y = float(shift[0]), float(shift[1])
    return tuple(
        (rounded(base_x + shift_x), rounded(base_y + shift_y))
        for base_x, base_y in BASE_POINTS
    )


def classify_points(
    points: Sequence[Sequence[float]],
    interstitial_floor: float = DEFAULT_INTERSTITIAL_FLOOR,
) -> tuple[str, bool, str | None]:
    """Classify a cell, returning (class, rejected, rejection_reason).

    ``mixed`` is the audit-visible rejected class.  It covers both a literal
    mixture of inside and outside and an all-in-hull cell that misses the declared
    interstitial d_C floor; ``rejection_reason`` distinguishes the two cases.
    """

    if not points:
        raise ValueError("A cell must contain at least one point")
    inside = [point_in_box(point, OFFICIAL_BBOX) for point in points]
    distances = [distance_to_official_grid(point) for point in points]
    if all(not value for value in inside):
        return "extrapolative", False, None
    if all(inside):
        if min(distances) + EPSILON >= interstitial_floor:
            return "interstitial", False, None
        return "mixed", True, "inside_hull_below_interstitial_d_c_floor"
    return "mixed", True, "inside_outside_mixture"


def shift_coordinates(shift: Sequence[float]) -> tuple[float, float]:
    """Return rho and omega exactly as frozen in INTRINSIC_DOMAIN.md."""

    width_x = OFFICIAL_BBOX[1] - OFFICIAL_BBOX[0]
    width_y = OFFICIAL_BBOX[3] - OFFICIAL_BBOX[2]
    sigma_x = width_x / math.sqrt(12.0)
    sigma_y = width_y / math.sqrt(12.0)
    shift_x, shift_y = float(shift[0]), float(shift[1])
    rho = math.hypot(shift_x / sigma_x, shift_y / sigma_y)
    omega = max(0.0, 1.0 - abs(shift_x) / width_x) * max(
        0.0, 1.0 - abs(shift_y) / width_y
    )
    return rho, omega


def axis_class(shift: Sequence[float]) -> str:
    shift_x, shift_y = float(shift[0]), float(shift[1])
    x_nonzero = abs(shift_x) > EPSILON
    y_nonzero = abs(shift_y) > EPSILON
    if x_nonzero and y_nonzero:
        return "diagonal"
    if x_nonzero:
        return "x_shift"
    if y_nonzero:
        return "y_shift"
    return "zero_shift"


def y_shift_sign_band(shift: Sequence[float]) -> str:
    """Return the frustum-relevant sign band used for ranking diversity."""

    shift_y = float(shift[1])
    if shift_y < -EPSILON:
        return "negative"
    if shift_y > EPSILON:
        return "positive"
    return "zero"


def distance_band(d_c_mean: float) -> str:
    """Display band used solely for geometry-only ranking diversity."""

    if d_c_mean <= 1.5 + EPSILON:
        return "NEAR"
    if d_c_mean <= 3.5 + EPSILON:
        return "MID"
    return "FAR"


def taint_status(
    shift: Sequence[float], points: Sequence[Sequence[float]]
) -> tuple[bool, list[str], float]:
    exact_matches = [
        vector
        for vector in TAINTED_SHIFT_VECTORS
        if normalized_distance(shift, vector) <= EPSILON
    ]
    clearance = min(
        normalized_distance(point, tainted_position)
        for point in points
        for tainted_position in TAINTED_POSITIONS
    )
    reasons: list[str] = []
    if exact_matches:
        reasons.append("exact_tuning_shift_vector")
    if clearance <= TAINT_RADIUS_NORMALIZED + EPSILON:
        reasons.append("shifted_point_within_taint_radius")
    return bool(reasons), reasons, clearance


def build_cell(
    kx: int,
    ky: int,
    lattice_step_x: float,
    lattice_step_y: float,
    interstitial_floor: float,
) -> dict[str, Any]:
    shift = (rounded(kx * lattice_step_x), rounded(ky * lattice_step_y))
    points = shifted_points(shift)
    distances = [distance_to_official_grid(point) for point in points]
    cell_class, rejected, rejection_reason = classify_points(
        points, interstitial_floor
    )
    rho, omega = shift_coordinates(shift)
    tainted, taint_reasons, taint_clearance = taint_status(shift, points)
    point_records = []
    for point_index, (base_point, requested_point, d_c) in enumerate(
        zip(BASE_POINTS, points, distances)
    ):
        point_records.append(
            {
                "point_index": point_index,
                "base_xy_m": [rounded(value) for value in base_point],
                "requested_xy_m": [rounded(value) for value in requested_point],
                "d_c": rounded(d_c),
            }
        )
    d_c_mean = sum(distances) / len(distances)
    return {
        "cell_id": f"kx_{kx:+04d}_ky_{ky:+04d}",
        "lattice_index": [kx, ky],
        "shift_vector_xy_m": [rounded(value) for value in shift],
        "class": cell_class,
        "rejected": rejected,
        "rejection_reason": rejection_reason,
        "axis_class": axis_class(shift),
        "points": point_records,
        "d_c_min": rounded(min(distances)),
        "d_c_mean": rounded(d_c_mean),
        "d_c_band": distance_band(d_c_mean),
        "rho": rounded(rho),
        "omega": rounded(omega),
        "tainted": tainted,
        "taint_reasons": taint_reasons,
        "taint_clearance_normalized": rounded(taint_clearance),
        "validation_rank": None,
    }


def integer_lattice_range(lower: float, upper: float, step: float) -> range:
    first = math.ceil((lower - EPSILON) / step)
    last = math.floor((upper + EPSILON) / step)
    return range(first, last + 1)


def admissible_shift_bounds() -> tuple[float, float, float, float]:
    """Bounds keeping every paired point in both the domain and frustum y window."""

    allowed_y_min = max(REACH_DOMAIN[2], FRUSTUM_Y_WINDOW[0])
    allowed_y_max = min(REACH_DOMAIN[3], FRUSTUM_Y_WINDOW[1])
    if allowed_y_min > allowed_y_max:
        raise ValueError("Reach domain and frustum y window do not overlap")
    return (
        REACH_DOMAIN[0] - min(x for x, _ in BASE_POINTS),
        REACH_DOMAIN[1] - max(x for x, _ in BASE_POINTS),
        allowed_y_min - min(y for _, y in BASE_POINTS),
        allowed_y_max - max(y for _, y in BASE_POINTS),
    )


def rank_validation_cells(cells: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Greedily rank untainted admissible cells by the frozen geometry rule."""

    remaining = [cell for cell in cells if not cell["rejected"] and not cell["tainted"]]
    ranked: list[dict[str, Any]] = []
    seen_classes: set[str] = set()
    seen_bands: set[str] = set()
    seen_axes: set[str] = set()
    seen_extrapolative_y_bands: set[str] = set()
    class_priority = {"extrapolative": 1, "interstitial": 0}

    while remaining:
        def priority(cell: dict[str, Any]) -> tuple[Any, ...]:
            new_class = cell["class"] not in seen_classes
            y_band = y_shift_sign_band(cell["shift_vector_xy_m"])
            new_extrapolative_y_band = (
                cell["class"] == "extrapolative"
                and y_band not in seen_extrapolative_y_bands
            )
            return (
                int(new_class),
                class_priority[cell["class"]] if new_class else 0,
                int(cell["d_c_band"] not in seen_bands),
                int(new_extrapolative_y_band),
                int(cell["axis_class"] not in seen_axes),
                cell["taint_clearance_normalized"],
                cell["d_c_mean"],
            )

        best = max(remaining, key=priority)
        remaining.remove(best)
        best["validation_rank"] = len(ranked) + 1
        ranked.append(best)
        seen_classes.add(best["class"])
        seen_bands.add(best["d_c_band"])
        seen_axes.add(best["axis_class"])
        if best["class"] == "extrapolative":
            seen_extrapolative_y_bands.add(
                y_shift_sign_band(best["shift_vector_xy_m"])
            )
    return ranked


def config_echo(
    interstitial_floor: float,
    lattice_divisor_x: int,
    lattice_divisor_y: int,
) -> dict[str, Any]:
    width_x = OFFICIAL_BBOX[1] - OFFICIAL_BBOX[0]
    width_y = OFFICIAL_BBOX[3] - OFFICIAL_BBOX[2]
    lattice_step_x = DX / lattice_divisor_x
    lattice_step_y = DY / lattice_divisor_y
    shift_bounds = tuple(rounded(value) for value in admissible_shift_bounds())
    kx_range = integer_lattice_range(shift_bounds[0], shift_bounds[1], lattice_step_x)
    ky_range = integer_lattice_range(shift_bounds[2], shift_bounds[3], lattice_step_y)
    return {
        "official_support": {
            "definition": "discrete_25_point_grid",
            "x_m": list(OFFICIAL_X),
            "y_m": list(OFFICIAL_Y),
            "spacing_xy_m": [DX, DY],
            "bbox_xy_m": list(OFFICIAL_BBOX),
        },
        "robot_base_xy_m": list(ROBOT_BASE_XY),
        "reach_domain_xy_m": list(REACH_DOMAIN),
        "frustum_evidence_constraint": {
            "shifted_y_window_m": list(FRUSTUM_Y_WINDOW),
            "handling": "all_six_candidate_points_must_lie_inside_inclusively",
            "evidence": "cluster_reset_only_geometry_job_2057935",
        },
        "base_subgrid": {
            "official_column_indices": [3, 4],
            "official_row_indices": [1, 2, 3],
            "points_xy_m": [list(point) for point in BASE_POINTS],
            "pairing": "rigid_translation_preserved",
        },
        "lattice": {
            "origin_xy_m": [0.0, 0.0],
            "step_xy_m": [lattice_step_x, lattice_step_y],
            "spacing_divisors_xy": [lattice_divisor_x, lattice_divisor_y],
            "admissible_shift_bounds_xy_m": list(shift_bounds),
            "enumerated_index_bounds": [
                [kx_range.start, kx_range.stop - 1],
                [ky_range.start, ky_range.stop - 1],
            ],
            "rationale": (
                "eighth-spacing x resolves the narrow declared reach strip; "
                "half-spacing y gives distinct 5.5 cm bands inside the measured "
                "frustum window; selection remains geometry-only"
            ),
        },
        "classification": {
            "extrapolative": "all_six_points_outside_official_bbox",
            "interstitial": (
                "all_six_points_inside_official_hull_and_each_d_c_at_least_floor"
            ),
            "mixed": "rejected_otherwise",
            "interstitial_d_c_floor": interstitial_floor,
            "bbox_boundary_is_inside": True,
        },
        "distance_field": {
            "definition": "min_c_norm_diag_dx_dy_inverse_p_minus_c",
            "normalizer_xy_m": [DX, DY],
            "cell_band_statistic": "mean_of_six_point_d_c_values",
            "bands": {
                "NEAR": [0.0, 1.5],
                "MID": [1.5, 3.5],
                "FAR": [3.5, None],
            },
            "nominal_near_range_from_task": [0.5, 1.5],
            "band_boundary_convention": (
                "NEAR_le_1.5_MID_le_3.5_FAR_gt_3.5; values below the nominal "
                "0.5 near edge remain NEAR rather than creating a post-hoc band"
            ),
        },
        "rho_omega": {
            "sigma_xy_m": [
                rounded(width_x / math.sqrt(12.0)),
                rounded(width_y / math.sqrt(12.0)),
            ],
            "rho": "norm_l2_of_shift_divided_by_sigma",
            "omega": "product_max_0_1_minus_abs_shift_divided_by_bbox_width",
        },
        "taint": {
            "exact_shift_vectors_xy_m": [list(value) for value in TAINTED_SHIFT_VECTORS],
            "positions_xy_m": [list(value) for value in TAINTED_POSITIONS],
            "normalized_radius": TAINT_RADIUS_NORMALIZED,
            "distance_normalizer_xy_m": [DX, DY],
            "handling": "emit_with_tainted_true_exclude_from_validation_rank",
        },
        "ranking": {
            "algorithm": "deterministic_greedy_lexicographic_coverage",
            "criteria": [
                "new_class_with_extrapolative_first",
                "new_d_c_mean_band",
                "new_extrapolative_y_shift_sign_band",
                "new_axis_class",
                "maximum_minimum_normalized_clearance_from_tainted_positions",
                "larger_d_c_mean_tiebreak",
                "lattice_enumeration_order_final_tiebreak",
            ],
            "axis_classes": ["x_shift", "y_shift", "diagonal"],
            "extrapolative_y_shift_sign_bands": ["negative", "zero", "positive"],
            "tainted_cells_ranked": False,
        },
        "determinism": {
            "randomness": "none",
            "clock_metadata": "none",
            "json_sort_keys": True,
        },
    }


def generate_payload(
    interstitial_floor: float = DEFAULT_INTERSTITIAL_FLOOR,
    lattice_divisor_x: int = DEFAULT_LATTICE_DIVISOR_X,
    lattice_divisor_y: int = DEFAULT_LATTICE_DIVISOR_Y,
) -> dict[str, Any]:
    if not math.isfinite(interstitial_floor) or interstitial_floor < 0:
        raise ValueError("interstitial_floor must be finite and non-negative")
    if lattice_divisor_x <= 0 or lattice_divisor_y <= 0:
        raise ValueError("lattice divisors must be positive integers")

    step_x = DX / lattice_divisor_x
    step_y = DY / lattice_divisor_y
    min_shift_x, max_shift_x, min_shift_y, max_shift_y = admissible_shift_bounds()

    all_domain_cells: list[dict[str, Any]] = []
    for kx, ky in product(
        integer_lattice_range(min_shift_x, max_shift_x, step_x),
        integer_lattice_range(min_shift_y, max_shift_y, step_y),
    ):
        cell = build_cell(kx, ky, step_x, step_y, interstitial_floor)
        if not all(
            point_in_box(point["requested_xy_m"], REACH_DOMAIN)
            for point in cell["points"]
        ):
            raise AssertionError("Derived lattice bounds admitted an out-of-domain point")
        if not all(
            FRUSTUM_Y_WINDOW[0] - EPSILON
            <= point["requested_xy_m"][1]
            <= FRUSTUM_Y_WINDOW[1] + EPSILON
            for point in cell["points"]
        ):
            raise AssertionError("Derived lattice bounds admitted an out-of-frustum-y point")
        all_domain_cells.append(cell)

    admissible = [cell for cell in all_domain_cells if not cell["rejected"]]
    rejected = [cell for cell in all_domain_cells if cell["rejected"]]
    ranked = rank_validation_cells(admissible)
    n_extrapolative = sum(cell["class"] == "extrapolative" for cell in admissible)
    n_interstitial = sum(cell["class"] == "interstitial" for cell in admissible)
    untainted = [cell for cell in admissible if not cell["tainted"]]

    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "build_field_geometry.py",
        "config": config_echo(
            interstitial_floor, lattice_divisor_x, lattice_divisor_y
        ),
        "summary": {
            "n_domain_lattice_cells": len(all_domain_cells),
            "n_admissible_cells": len(admissible),
            "n_rejected_cells": len(rejected),
            "n_extrapolative": n_extrapolative,
            "n_interstitial": n_interstitial,
            "n_tainted_admissible": sum(cell["tainted"] for cell in admissible),
            "n_untainted": len(untainted),
            "n_untainted_extrapolative": sum(
                cell["class"] == "extrapolative" for cell in untainted
            ),
            "n_untainted_interstitial": sum(
                cell["class"] == "interstitial" for cell in untainted
            ),
        },
        "cells": admissible,
        "ranked_validation_cells": ranked,
        "rejected_cells": rejected,
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("field_geometry_candidates.json"),
    )
    parser.add_argument(
        "--interstitial-floor", type=float, default=DEFAULT_INTERSTITIAL_FLOOR
    )
    parser.add_argument(
        "--lattice-divisor-x", type=int, default=DEFAULT_LATTICE_DIVISOR_X
    )
    parser.add_argument(
        "--lattice-divisor-y", type=int, default=DEFAULT_LATTICE_DIVISOR_Y
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = generate_payload(
        interstitial_floor=args.interstitial_floor,
        lattice_divisor_x=args.lattice_divisor_x,
        lattice_divisor_y=args.lattice_divisor_y,
    )
    atomic_write_json(args.output, payload)
    for cell in payload["cells"]:
        rank = (
            str(cell["validation_rank"])
            if cell["validation_rank"] is not None
            else "excluded_tainted"
        )
        shift_x, shift_y = cell["shift_vector_xy_m"]
        print(
            "FIELD_GEO_CELL "
            f"v=({shift_x:+.8f},{shift_y:+.8f}) "
            f"class={cell['class']} dC_min={cell['d_c_min']:.6f} "
            f"tainted={str(cell['tainted']).lower()} rank={rank}",
            flush=True,
        )
    summary = payload["summary"]
    print(
        "FIELD_GEO_SUMMARY "
        f"n_extrapolative={summary['n_extrapolative']} "
        f"n_interstitial={summary['n_interstitial']} "
        f"n_untainted={summary['n_untainted']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
