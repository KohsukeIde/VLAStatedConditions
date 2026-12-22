#!/usr/bin/env python3
"""Reset-only validity probe for the generated translation cells.

The driver never imports or instantiates the scripted reference, never calls
``env.step``, and never runs a learned policy.  Every point is only reset
through the same explicit SimplerEnv build/reset path the episodes use, then
checked for five geometry conditions: the can rests on the table, lies inside
the camera frustum, does not drift after settling, does not start in a success
state, and the simulator state is finite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from build_field_geometry import (
    BASE_POINTS,
    FRUSTUM_Y_WINDOW,
    SCHEMA_VERSION as CANDIDATE_SCHEMA_VERSION,
    generate_payload,
    rounded,
)


SCHEMA_VERSION = "field-geometry-validity-v1"
ENV_ID = "GraspSingleOpenedCokeCanInScene-v0"
SCENE_NAME = "google_pick_coke_can_1_v4"
ROBOT_NAME = "google_robot_static"
URDF_VERSION = "recolor_tabletop_visual_matching_1"
CONTROL_MODE = (
    "arm_pd_ee_delta_pose_align_interpolate_by_planner_"
    "gripper_pd_joint_target_delta_pos_interpolate_by_planner"
)
CONTROL_FREQ = 3
SIM_FREQ = 501
MAX_EPISODE_STEPS = 80
ROBOT_INIT_XY = (0.35, 0.20)
ROBOT_INIT_QUAT_WXYZ = (0.0, 0.0, 0.0, 1.0)
DEFAULT_RGB_OVERLAY = Path(
    "./ManiSkill2_real2sim/data/real_inpainting/google_coke_can_real_eval_1.png"
)
DEFAULT_CANDIDATES = Path(__file__).with_name("field_geometry_candidates.json")
DEFAULT_TOP_K = 8
TABLE_HEIGHT_PROXY_TOLERANCE_M = 0.03
DEFAULT_MAX_SETTLE_DRIFT_M = 0.01
BASE_SEED = 27000


def as_list(value: Any) -> Any:
    converter = getattr(value, "tolist", None)
    return converter() if callable(converter) else value


def numeric_sequence(value: Any, expected_length: int, name: str) -> list[float]:
    value = as_list(value)
    if not isinstance(value, (list, tuple)) or len(value) != expected_length:
        raise ValueError(f"{name} must have length {expected_length}, got {value!r}")
    result = [float(item) for item in value]
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} contains a non-finite value: {result!r}")
    return result


def nested_matrix(
    value: Any, expected_rows: int, expected_columns: int, name: str
) -> list[list[float]]:
    value = as_list(value)
    if not isinstance(value, (list, tuple)) or len(value) != expected_rows:
        raise ValueError(f"{name} must have {expected_rows} rows")
    return [
        numeric_sequence(row, expected_columns, f"{name}[{row_index}]")
        for row_index, row in enumerate(value)
    ]


def matrix_vector(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> list[float]:
    return [
        sum(float(coefficient) * float(value) for coefficient, value in zip(row, vector))
        for row in matrix
    ]


def cross(first: Sequence[float], second: Sequence[float]) -> tuple[float, float, float]:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def rotate_wxyz(quaternion: Sequence[float], vector: Sequence[float]) -> list[float]:
    """Rotate a 3-vector by a normalized wxyz quaternion without NumPy."""

    w, x, y, z = numeric_sequence(quaternion, 4, "actor quaternion")
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        raise ValueError("actor quaternion has zero norm")
    w, x, y, z = (value / norm for value in (w, x, y, z))
    q_vector = (x, y, z)
    source = numeric_sequence(vector, 3, "vector")
    first_cross = cross(q_vector, source)
    twice_cross = tuple(2.0 * value for value in first_cross)
    second_cross = cross(q_vector, twice_cross)
    return [
        source[index] + w * twice_cross[index] + second_cross[index]
        for index in range(3)
    ]


def asset_bbox_world_corners(state_env: Any) -> tuple[list[list[float]], str]:
    model_info = state_env.model_db.get(state_env.model_id, {})
    bbox = model_info.get("bbox")
    if not isinstance(bbox, Mapping):
        raise ValueError("installed asset database has no bbox")
    bbox_min = numeric_sequence(bbox.get("min"), 3, "asset bbox min")
    bbox_max = numeric_sequence(bbox.get("max"), 3, "asset bbox max")
    if not all(high > low for low, high in zip(bbox_min, bbox_max)):
        raise ValueError(f"invalid asset bbox: min={bbox_min}, max={bbox_max}")
    scale = float(state_env.model_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid model scale: {scale!r}")
    pose = state_env.obj.pose
    position = numeric_sequence(pose.p, 3, "actor position")
    quaternion = numeric_sequence(pose.q, 4, "actor quaternion")
    corners = []
    for local_corner in product(
        (bbox_min[0], bbox_max[0]),
        (bbox_min[1], bbox_max[1]),
        (bbox_min[2], bbox_max[2]),
    ):
        rotated = rotate_wxyz(
            quaternion, [scale * coordinate for coordinate in local_corner]
        )
        corners.append(
            [rotated[index] + position[index] for index in range(3)]
        )
    return corners, "installed_asset_db"


def finite_tree(value: Any) -> tuple[bool, int]:
    value = as_list(value)
    if isinstance(value, Mapping):
        checked = 0
        for child in value.values():
            finite, count = finite_tree(child)
            if not finite:
                return False, checked + count
            checked += count
        return True, checked
    if isinstance(value, (list, tuple)):
        checked = 0
        for child in value:
            finite, count = finite_tree(child)
            if not finite:
                return False, checked + count
            checked += count
        return True, checked
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False, 0
    return math.isfinite(number), 1


def initial_success_diagnostic(state_env: Any) -> dict[str, Any]:
    evaluate = getattr(state_env, "evaluate", None)
    if not callable(evaluate):
        return {
            "initial_success": None,
            "no_initial_success": None,
            "initial_success_error": "evaluate_not_available",
        }
    try:
        evaluation = evaluate()
        if not isinstance(evaluation, Mapping):
            raise TypeError(f"evaluate returned {type(evaluation).__name__}, not a mapping")
        if "success" in evaluation:
            success = bool(evaluation["success"])
        elif "is_success" in evaluation:
            success = bool(evaluation["is_success"])
        else:
            raise KeyError("evaluate result lacks explicit success/is_success")
        return {
            "initial_success": success,
            "no_initial_success": not success,
            "initial_success_error": None,
        }
    except Exception as exc:
        return {
            "initial_success": None,
            "no_initial_success": None,
            "initial_success_error": f"{type(exc).__name__}: {exc}",
        }


def finite_state_diagnostic(state_env: Any) -> dict[str, Any]:
    get_state = getattr(state_env, "get_state", None)
    if not callable(get_state):
        return {
            "finite_sim_state": None,
            "finite_state_values_checked": 0,
            "finite_state_error": "get_state_not_available",
        }
    try:
        finite, count = finite_tree(get_state())
        return {
            "finite_sim_state": bool(finite and count > 0),
            "finite_state_values_checked": count,
            "finite_state_error": None if count > 0 else "empty_sim_state",
        }
    except Exception as exc:
        return {
            "finite_sim_state": None,
            "finite_state_values_checked": 0,
            "finite_state_error": f"{type(exc).__name__}: {exc}",
        }


def geometry_diagnostic(
    state_env: Any,
    requested_xy: Sequence[float],
    max_settle_drift_m: float,
) -> dict[str, Any]:
    """Evaluate the reset-only geometry gate, fail-closed per component."""

    result: dict[str, Any] = {
        "bbox_source": None,
        "bbox_bottom_z_m": None,
        "scene_table_height_m": None,
        "bbox_bottom_minus_table_m": None,
        "post_settle_xy_drift_m": None,
        "on_table_proxy": None,
        "settle_drift_ok": None,
        "bbox_in_frame": None,
        "camera_depth_min_m": None,
        "bbox_pixel_bounds_uv": None,
        "camera_size_wh": None,
        "bbox_diagnostic_error": None,
        "camera_diagnostic_error": None,
    }

    corners: list[list[float]] | None = None
    try:
        corners, bbox_source = asset_bbox_world_corners(state_env)
        result["bbox_source"] = bbox_source
        bbox_bottom_z = min(corner[2] for corner in corners)
        table_height = float(state_env.scene_table_height)
        bottom_minus_table = bbox_bottom_z - table_height
        actor_position = numeric_sequence(state_env.obj.pose.p, 3, "actor position")
        settle_drift = math.hypot(
            actor_position[0] - float(requested_xy[0]),
            actor_position[1] - float(requested_xy[1]),
        )
        result.update(
            {
                "bbox_bottom_z_m": bbox_bottom_z,
                "scene_table_height_m": table_height,
                "bbox_bottom_minus_table_m": bottom_minus_table,
                "post_settle_xy_drift_m": settle_drift,
                "on_table_proxy": (
                    math.isfinite(bottom_minus_table)
                    and abs(bottom_minus_table) <= TABLE_HEIGHT_PROXY_TOLERANCE_M
                ),
                "settle_drift_ok": (
                    math.isfinite(settle_drift)
                    and settle_drift <= max_settle_drift_m
                ),
            }
        )
    except Exception as exc:
        result["bbox_diagnostic_error"] = f"{type(exc).__name__}: {exc}"

    if corners is not None:
        try:
            camera_name = "overhead_camera"
            params = state_env.get_camera_params()[camera_name]
            extrinsic = nested_matrix(params["extrinsic_cv"], 4, 4, "extrinsic_cv")
            intrinsic = nested_matrix(params["intrinsic_cv"], 3, 3, "intrinsic_cv")
            camera_points = [
                matrix_vector(extrinsic, [corner[0], corner[1], corner[2], 1.0])[:3]
                for corner in corners
            ]
            depths = [point[2] for point in camera_points]
            projected = [matrix_vector(intrinsic, point) for point in camera_points]
            if any(abs(value[2]) <= 1e-12 for value in projected):
                raise ValueError("bbox projection has zero homogeneous depth")
            uv = [
                [value[0] / value[2], value[1] / value[2]] for value in projected
            ]
            camera = state_env._cameras[camera_name].camera
            width, height = int(camera.width), int(camera.height)
            in_frame = bool(
                all(depth > 0 and math.isfinite(depth) for depth in depths)
                and all(
                    math.isfinite(pixel[0])
                    and math.isfinite(pixel[1])
                    and 0 <= pixel[0] < width
                    and 0 <= pixel[1] < height
                    for pixel in uv
                )
            )
            result.update(
                {
                    "bbox_in_frame": in_frame,
                    "camera_depth_min_m": min(depths),
                    "bbox_pixel_bounds_uv": [
                        min(pixel[0] for pixel in uv),
                        min(pixel[1] for pixel in uv),
                        max(pixel[0] for pixel in uv),
                        max(pixel[1] for pixel in uv),
                    ],
                    "camera_size_wh": [width, height],
                }
            )
        except Exception as exc:
            result["camera_diagnostic_error"] = f"{type(exc).__name__}: {exc}"

    result.update(initial_success_diagnostic(state_env))
    result.update(finite_state_diagnostic(state_env))
    checks = {
        "table_containment": result["on_table_proxy"] is True,
        "camera_frustum_containment": result["bbox_in_frame"] is True,
        "post_settle_drift": result["settle_drift_ok"] is True,
        "no_initial_success": result["no_initial_success"] is True,
        "finite_sim_state": result["finite_sim_state"] is True,
    }
    result["validity_checks"] = checks
    result["valid"] = all(checks.values())
    return result


def build_env(rgb_overlay_path: Path) -> Any:
    from simpler_env.utils.env.env_builder import (
        build_maniskill2_env,
        get_robot_control_mode,
    )

    control_mode = get_robot_control_mode(ROBOT_NAME, "scripted_reference")
    if control_mode != CONTROL_MODE:
        raise RuntimeError(
            f"Installed control mode drift: {control_mode!r} != {CONTROL_MODE!r}"
        )
    env = build_maniskill2_env(
        ENV_ID,
        upright=True,
        urdf_version=URDF_VERSION,
        prepackaged_config=False,
        obs_mode="rgbd",
        robot=ROBOT_NAME,
        sim_freq=SIM_FREQ,
        control_mode=control_mode,
        control_freq=CONTROL_FREQ,
        max_episode_steps=MAX_EPISODE_STEPS,
        scene_name=SCENE_NAME,
        camera_cfgs={"add_segmentation": True},
        rgb_overlay_path=str(rgb_overlay_path),
    )
    expected_low = [-1.0, -1.0, -1.0, -math.pi / 2, -math.pi / 2, -math.pi / 2, -1.0]
    expected_high = [-value for value in expected_low]
    action_space = env.action_space
    low = numeric_sequence(action_space.low, 7, "action_space.low")
    high = numeric_sequence(action_space.high, 7, "action_space.high")
    if getattr(action_space, "shape", None) != (7,):
        raise RuntimeError(f"Expected 7-D action space, got {action_space}")
    if not all(
        math.isclose(actual, expected, abs_tol=1e-6)
        for actual, expected in zip(low + high, expected_low + expected_high)
    ):
        raise RuntimeError(f"Installed action bounds drifted: low={low}, high={high}")
    print(
        "FIELD_GEO_ACTION_SPACE "
        f"shape=7 low={low} high={high}",
        flush=True,
    )
    return env


def load_ranked_candidates(
    path: Path, top_k: int
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_version") != CANDIDATE_SCHEMA_VERSION:
        raise ValueError(
            f"Candidate schema drift: {payload.get('schema_version')!r} "
            f"!= {CANDIDATE_SCHEMA_VERSION!r}"
        )
    try:
        classification = payload["config"]["classification"]
        lattice = payload["config"]["lattice"]
        divisors = lattice["spacing_divisors_xy"]
        expected_payload = generate_payload(
            interstitial_floor=float(classification["interstitial_d_c_floor"]),
            lattice_divisor_x=int(divisors[0]),
            lattice_divisor_y=int(divisors[1]),
        )
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"Candidate config echo is incomplete: {exc}") from exc
    if payload != expected_payload:
        raise ValueError(
            "Candidate JSON does not exactly match deterministic regeneration; "
            "refusing hand-edited class/taint/rank metadata"
        )
    candidate_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    ranked = payload.get("ranked_validation_cells")
    if not isinstance(ranked, list) or not ranked:
        raise ValueError("Candidate JSON has no ranked_validation_cells")
    selected = ranked[:top_k]
    seen_shifts: set[tuple[float, float]] = set()
    for expected_rank, cell in enumerate(selected, start=1):
        if cell.get("validation_rank") != expected_rank:
            raise ValueError("Candidate ranks are not consecutive from one")
        if cell.get("tainted") is not False or cell.get("rejected") is not False:
            raise ValueError(f"Ranked cell {expected_rank} is tainted or rejected")
        shift = numeric_sequence(cell.get("shift_vector_xy_m"), 2, "shift vector")
        shift_key = (shift[0], shift[1])
        if shift_key in seen_shifts:
            raise ValueError(f"Duplicate ranked shift vector: {shift}")
        seen_shifts.add(shift_key)
        expected_points = [
            [rounded(base_x + shift[0]), rounded(base_y + shift[1])]
            for base_x, base_y in BASE_POINTS
        ]
        actual_points = [point["requested_xy_m"] for point in cell.get("points", [])]
        if actual_points != expected_points:
            raise ValueError(f"Ranked cell {expected_rank} does not preserve fixed B0 pairing")
        if any(
            not FRUSTUM_Y_WINDOW[0] <= float(point[1]) <= FRUSTUM_Y_WINDOW[1]
            for point in actual_points
        ):
            raise ValueError(
                f"Ranked cell {expected_rank} leaves the measured frustum y window"
            )
    return payload, selected, candidate_sha256


def unwrapped(env: Any) -> Any:
    return getattr(env, "unwrapped", env)


def reset_and_validate_point(
    env: Any,
    cell: Mapping[str, Any],
    point_index: int,
    requested_xy: Sequence[float],
    max_settle_drift_m: float,
) -> dict[str, Any]:
    seed = BASE_SEED + point_index
    try:
        env.reset(
            seed=seed,
            options={
                "robot_init_options": {
                    "init_xy": list(ROBOT_INIT_XY),
                    "init_rot_quat": list(ROBOT_INIT_QUAT_WXYZ),
                },
                "obj_init_options": {"init_xy": list(requested_xy)},
            },
        )
        diagnostic = geometry_diagnostic(
            unwrapped(env), requested_xy, max_settle_drift_m
        )
        error = None
    except Exception as exc:
        diagnostic = {
            "validity_checks": {
                "table_containment": False,
                "camera_frustum_containment": False,
                "post_settle_drift": False,
                "no_initial_success": False,
                "finite_sim_state": False,
            },
            "valid": False,
        }
        error = f"{type(exc).__name__}: {exc}"
    record = {
        "point_index": point_index,
        "seed": seed,
        "base_xy_m": list(BASE_POINTS[point_index]),
        "requested_xy_m": [float(value) for value in requested_xy],
        "valid": bool(diagnostic["valid"]),
        "reset_or_diagnostic_error": error,
        "geometry_diagnostic": diagnostic,
    }
    checks = diagnostic["validity_checks"]
    drift = diagnostic.get("post_settle_xy_drift_m")
    drift_marker = "na" if drift is None else f"{float(drift):.6f}"
    shift_x, shift_y = cell["shift_vector_xy_m"]
    print(
        "FIELD_GEO_POINT "
        f"rank={cell['validation_rank']} v=({shift_x:+.8f},{shift_y:+.8f}) "
        f"idx={point_index} table={int(checks['table_containment'])} "
        f"frustum={int(checks['camera_frustum_containment'])} "
        f"drift_ok={int(checks['post_settle_drift'])} drift_m={drift_marker} "
        f"no_initial_success={int(checks['no_initial_success'])} "
        f"finite={int(checks['finite_sim_state'])} valid={int(record['valid'])}",
        flush=True,
    )
    return record


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_write_summary(
    path: Path,
    result_path: Path,
    result_sha256: str,
    candidates_path: Path,
    candidates_sha256: str,
    top_k: int,
    n_cells: int,
    n_all_valid: int,
) -> None:
    validity = "PASS" if n_cells > 0 and n_all_valid == n_cells else "FAIL"
    reason = "ALL_SELECTED_CELLS_VALID" if validity == "PASS" else "ONE_OR_MORE_SELECTED_CELLS_INVALID"
    lines = [
        "STATUS=OK",
        "PROBE=FIELD_GEO_VALIDITY",
        "PROBE_OK=1",
        f"FIELD_GEO_VALIDITY={validity}",
        f"REASON={reason}",
        f"TOP_K={top_k}",
        f"N_CELLS_SELECTED={n_cells}",
        f"N_CELLS_ALL_VALID={n_all_valid}",
        f"N_POINTS_SELECTED={n_cells * len(BASE_POINTS)}",
        f"RESULT_JSON={result_path.resolve()}",
        f"RESULT_SHA256={result_sha256}",
        f"CANDIDATES_JSON={candidates_path.resolve()}",
        f"CANDIDATES_SHA256={candidates_sha256}",
        f"UTC={datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        "SUMMARY_COMPLETE=1",
    ]
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates-json", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--summary", type=Path, required=True,
        help="KEY=VALUE summary of the validity probe",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--rgb-overlay-path", type=Path, default=DEFAULT_RGB_OVERLAY)
    parser.add_argument(
        "--max-settle-drift-m", type=float, default=DEFAULT_MAX_SETTLE_DRIFT_M
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    if not math.isfinite(args.max_settle_drift_m) or args.max_settle_drift_m < 0:
        raise ValueError("--max-settle-drift-m must be finite and non-negative")
    candidate_payload, selected, candidate_sha256 = load_ranked_candidates(
        args.candidates_json, args.top_k
    )
    print(
        "FIELD_GEO_PROBE_BEGIN "
        f"n_cells={len(selected)} top_k={args.top_k} "
        f"n_points_per_cell={len(BASE_POINTS)} controller=none policy=none",
        flush=True,
    )
    env = build_env(args.rgb_overlay_path)
    cell_results: list[dict[str, Any]] = []
    try:
        for cell in selected:
            point_results = [
                reset_and_validate_point(
                    env,
                    cell,
                    point_index,
                    point["requested_xy_m"],
                    args.max_settle_drift_m,
                )
                for point_index, point in enumerate(cell["points"])
            ]
            all_valid = all(point["valid"] for point in point_results)
            cell_result = {
                "cell_id": cell["cell_id"],
                "validation_rank": cell["validation_rank"],
                "shift_vector_xy_m": cell["shift_vector_xy_m"],
                "class": cell["class"],
                "d_c_band": cell["d_c_band"],
                "d_c_min": cell["d_c_min"],
                "d_c_mean": cell["d_c_mean"],
                "axis_class": cell["axis_class"],
                "tainted": cell["tainted"],
                "rejected": cell["rejected"],
                "taint_clearance_normalized": cell[
                    "taint_clearance_normalized"
                ],
                "n_valid_points": sum(point["valid"] for point in point_results),
                "n_points": len(point_results),
                "all_valid": all_valid,
                "points": point_results,
            }
            cell_results.append(cell_result)
            shift_x, shift_y = cell["shift_vector_xy_m"]
            print(
                "FIELD_GEO_CELL_VALIDITY "
                f"rank={cell['validation_rank']} "
                f"v=({shift_x:+.8f},{shift_y:+.8f}) "
                f"n_valid={cell_result['n_valid_points']}/{cell_result['n_points']} "
                f"all_valid={int(all_valid)}",
                flush=True,
            )
    finally:
        env.close()

    valid_cells = [
        {
            "cell_id": cell["cell_id"],
            "validation_rank": cell["validation_rank"],
            "shift_vector_xy_m": cell["shift_vector_xy_m"],
            "class": cell["class"],
            "d_c_band": cell["d_c_band"],
            "d_c_min": cell["d_c_min"],
            "d_c_mean": cell["d_c_mean"],
            "axis_class": cell["axis_class"],
            "tainted": cell["tainted"],
            "rejected": cell["rejected"],
            "taint_clearance_normalized": cell[
                "taint_clearance_normalized"
            ],
        }
        for cell in cell_results
        if cell["all_valid"]
    ]
    n_all_valid = len(valid_cells)
    validity = "PASS" if n_all_valid == len(cell_results) else "FAIL"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_candidate_schema_version": candidate_payload["schema_version"],
        "source_candidates_sha256": candidate_sha256,
        "summary": {
            "field_geo_validity": validity,
            "n_cells_selected": len(cell_results),
            "n_cells_all_valid": n_all_valid,
            "n_points_selected": len(cell_results) * len(BASE_POINTS),
            "n_points_valid": sum(cell["n_valid_points"] for cell in cell_results),
        },
        "valid_cells": valid_cells,
        "cells": cell_results,
        "config": {
            "probe_mode": "reset_only_no_controller_no_policy_no_env_step",
            "candidates_json": str(args.candidates_json.resolve()),
            "candidates_sha256": candidate_sha256,
            "top_k_requested": args.top_k,
            "env_id": ENV_ID,
            "scene_name": SCENE_NAME,
            "robot": ROBOT_NAME,
            "urdf_version": URDF_VERSION,
            "upright": True,
            "prepackaged_config": False,
            "control_mode": CONTROL_MODE,
            "control_freq": CONTROL_FREQ,
            "sim_freq": SIM_FREQ,
            "max_episode_steps": MAX_EPISODE_STEPS,
            "rgb_overlay_path": str(args.rgb_overlay_path),
            "robot_init_xy": list(ROBOT_INIT_XY),
            "robot_init_quat_wxyz": list(ROBOT_INIT_QUAT_WXYZ),
            "base_points_xy_m": [list(point) for point in BASE_POINTS],
            "candidate_frustum_y_window_m": list(FRUSTUM_Y_WINDOW),
            "base_seed": BASE_SEED,
            "table_height_proxy_tolerance_m": TABLE_HEIGHT_PROXY_TOLERANCE_M,
            "max_settle_drift_m": args.max_settle_drift_m,
            "required_checks": [
                "table_containment",
                "camera_frustum_containment",
                "post_settle_drift",
                "no_initial_success",
                "finite_sim_state",
            ],
        },
    }
    atomic_write_json(args.output, payload)
    result_sha256 = hashlib.sha256(args.output.read_bytes()).hexdigest()
    atomic_write_summary(
        args.summary,
        args.output,
        result_sha256,
        args.candidates_json,
        candidate_sha256,
        args.top_k,
        len(cell_results),
        n_all_valid,
    )
    print(
        "FIELD_GEO_VALIDITY "
        f"status={validity} n_cells={len(cell_results)} "
        f"n_all_valid={n_all_valid} result_sha256={result_sha256} "
        f"summary={args.summary.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
