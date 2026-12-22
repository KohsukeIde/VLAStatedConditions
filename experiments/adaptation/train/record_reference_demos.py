"""Record LIBERO-Object scripted-reference demos as LeRobotDataset v3.

This script does not modify scripted_reference.py. It imports the
existing privileged controller helpers and records the same phase-FSM actions
with camera observations. It writes image-parquet features matching
HuggingFaceVLA/libero rather than MP4 video, so the spawn guard is retained as
a defensive no-op for LeRobot/EGL compatibility.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import multiprocessing as mp
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


OFFICIAL_SCHEMA_FEATURES: dict[str, dict[str, Any]] = {
    "observation.images.image": {
        "dtype": "image",
        "shape": [256, 256, 3],
        "names": ["height", "width", "channel"],
        "fps": 10.0,
    },
    "observation.images.image2": {
        "dtype": "image",
        "shape": [256, 256, 3],
        "names": ["height", "width", "channel"],
        "fps": 10.0,
    },
    "observation.state": {
        "dtype": "float32",
        "shape": [8],
        "names": ["state"],
        "fps": 10.0,
    },
    "action": {
        "dtype": "float32",
        "shape": [7],
        "names": ["actions"],
        "fps": 10.0,
    },
}

RETRY_INIT_STRIDE = 7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record CURATED-N or BROAD-N scripted LIBERO demos in HuggingFaceVLA/libero schema."
    )
    parser.add_argument("--arm", choices=("curated", "broad"), required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--rs-idx", type=int, default=10)
    parser.add_argument("--camera-size", type=int, default=256)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--schema-info",
        default="hf_cache/hub/datasets--HuggingFaceVLA--libero/snapshots/*/meta/info.json",
        help="Glob or path for cached HuggingFaceVLA/libero meta/info.json.",
    )
    parser.add_argument("--allow-embedded-schema", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-failures", action="store_true")
    parser.add_argument("--hover-clearance", type=float, default=0.16)
    parser.add_argument("--lift-clearance", type=float, default=0.18)
    parser.add_argument("--basket-clearance", type=float, default=0.20)
    parser.add_argument("--grasp-z-offset", type=float, default=0.008)  # ref2-validated (21/21=1.00)
    parser.add_argument("--basket-z-offset", type=float, default=0.080)
    parser.add_argument("--xy-tol", type=float, default=0.018)
    parser.add_argument("--z-tol", type=float, default=0.018)
    parser.add_argument("--kp", type=float, default=1.6)
    parser.add_argument("--max-delta", type=float, default=0.03)  # ref2-validated slow transport
    parser.add_argument("--no-retry", action="store_true")
    parser.add_argument(
        "--max-attempts", type=int, default=4,
        help="init-state redraws per episode candidate. Curated exhaustion fails "
             "closed; broad exhaustion is coverage-ledgered and collection "
             "continues through the remaining (cell, init) pool.")
    return parser.parse_args()


def load_scripted_reference() -> Any:
    script_path = Path(__file__).with_name("scripted_reference.py")
    spec = importlib.util.spec_from_file_location("rs_scripted_reference", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import scripted_reference.py from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lerobot_features() -> dict[str, dict[str, Any]]:
    return {
        key: {
            "dtype": value["dtype"],
            "shape": tuple(value["shape"]),
            "names": value["names"],
        }
        for key, value in OFFICIAL_SCHEMA_FEATURES.items()
    }


def normalize_feature(feature: dict[str, Any]) -> dict[str, Any]:
    out = dict(feature)
    if "shape" in out:
        out["shape"] = [int(x) for x in out["shape"]]
    if "fps" in out:
        out["fps"] = float(out["fps"])
    return out


def verify_schema_info(args: argparse.Namespace) -> None:
    paths = sorted(glob.glob(os.path.expanduser(args.schema_info)))
    if not paths:
        if args.allow_embedded_schema:
            print(
                "SCHEMA_WARN no cached HuggingFaceVLA/libero info.json found; "
                "using embedded schema verified from upstream meta/info.json",
                flush=True,
            )
            return
        raise FileNotFoundError(
            f"No schema info.json matched {args.schema_info!r}. "
            "Pass --allow-embedded-schema only for smoke/local runs."
        )

    for path in paths:
        info = json.loads(Path(path).read_text(encoding="utf-8"))
        features = info.get("features", {})
        for key, expected in OFFICIAL_SCHEMA_FEATURES.items():
            actual = normalize_feature(features.get(key, {}))
            expected_norm = normalize_feature(expected)
            if actual != expected_norm:
                raise RuntimeError(
                    "SCHEMA_MISMATCH "
                    f"path={path} key={key} expected={expected_norm} actual={actual}"
                )
        fps = float(info.get("fps", -1))
        if not math.isclose(fps, float(args.fps), rel_tol=0.0, abs_tol=1e-6):
            raise RuntimeError(f"SCHEMA_MISMATCH path={path} fps expected={args.fps} actual={fps}")
    print(f"SCHEMA_OK checked={len(paths)} first={paths[0]}", flush=True)


def build_schedule(sr: Any, arm: str, episodes: int) -> list[tuple[float, float]]:
    if arm == "curated":
        return [(0.0, 0.0)] * episodes
    cells = broad_cells(sr)
    repeats = int(math.ceil(episodes / len(cells)))
    return (cells * repeats)[:episodes]


def broad_cells(sr: Any) -> list[tuple[float, float]]:
    cells = [(float(dx), float(dy)) for dx in sr.DX_GRID for dy in sr.DY_GRID]
    if not cells:
        raise RuntimeError("Broad arm has no cells")
    canonical_cells = [(sr.as_float(dx), sr.as_float(dy)) for dx, dy in cells]
    if len(set(canonical_cells)) != len(canonical_cells):
        raise RuntimeError(f"Broad arm has duplicate canonical cells: {canonical_cells}")
    return cells


def ordered_init_indices(start_index: int, init_state_count: int) -> list[int]:
    """Return every init index once, preserving the recorder's retry order first."""
    if init_state_count <= 0:
        raise ValueError("init_state_count must be positive")

    ordered: list[int] = []
    seen: set[int] = set()
    for offset in range(init_state_count):
        init_index = (start_index + offset * RETRY_INIT_STRIDE) % init_state_count
        if init_index not in seen:
            seen.add(init_index)
            ordered.append(init_index)
    # RETRY_INIT_STRIDE is coprime to LIBERO's 50 states, but complete the
    # permutation explicitly so a different state-bank size cannot shrink the pool.
    for offset in range(init_state_count):
        init_index = (start_index + offset) % init_state_count
        if init_index not in seen:
            seen.add(init_index)
            ordered.append(init_index)
    return ordered


def available_broad_init_indices(
    start_index: int,
    init_state_count: int,
    attempted_init_indices: set[int],
    max_attempts: int,
) -> list[int]:
    """Select distinct, not-yet-consumed states from one broad cell."""
    return [
        init_index
        for init_index in ordered_init_indices(start_index, init_state_count)
        if init_index not in attempted_init_indices
    ][:max(1, max_attempts)]


def coverage_cell_key(sr: Any, dx: float, dy: float) -> str:
    return f"{sr.as_float(dx)},{sr.as_float(dy)}"


def new_broad_coverage_ledger(
    args: argparse.Namespace,
    sr: Any,
    cells: list[tuple[float, float]],
) -> dict[str, Any]:
    return {
        "version": 1,
        "arm": "broad",
        "task": int(args.task),
        "requested_episodes": int(args.episodes),
        "recorded_episodes": 0,
        "complete": False,
        "count_semantics": {
            "attempted": "distinct (cell, init_index) reference rollout draws",
            "recorded": "draws accepted into the dataset",
            "skipped": "draws rejected because the reference did not succeed",
            "aborted": "draws started but not classified because collection errored",
        },
        "attempted": 0,
        "recorded": 0,
        "skipped": 0,
        "aborted": 0,
        "retry_exhaustions": [],
        "pool": {
            "cells": len(cells),
            "init_states_per_cell": None,
            "total": None,
            "attempted": 0,
            "remaining": None,
        },
        "cells": {
            coverage_cell_key(sr, dx, dy): {
                "dx": sr.as_float(dx),
                "dy": sr.as_float(dy),
                "attempted": 0,
                "recorded": 0,
                "skipped": 0,
                "aborted": 0,
                "retry_exhaustions": 0,
                "attempted_init_indices": [],
                "recorded_init_indices": [],
                "skipped_init_indices": [],
                "aborted_init_indices": [],
            }
            for dx, dy in cells
        },
    }


def refresh_broad_coverage_ledger(
    ledger: dict[str, Any],
    init_state_count: int | None,
) -> None:
    cell_rows = list(ledger["cells"].values())
    ledger["attempted"] = int(sum(row["attempted"] for row in cell_rows))
    ledger["recorded"] = int(sum(row["recorded"] for row in cell_rows))
    ledger["skipped"] = int(sum(row["skipped"] for row in cell_rows))
    ledger["aborted"] = int(sum(row["aborted"] for row in cell_rows))
    ledger["recorded_episodes"] = ledger["recorded"]
    ledger["pool"]["attempted"] = ledger["attempted"]
    if init_state_count is None:
        return
    pool_total = int(ledger["pool"]["cells"] * init_state_count)
    ledger["pool"]["init_states_per_cell"] = int(init_state_count)
    ledger["pool"]["total"] = pool_total
    ledger["pool"]["remaining"] = pool_total - ledger["attempted"]


def write_broad_coverage_ledger(
    path: Path,
    ledger: dict[str, Any],
    init_state_count: int | None,
) -> None:
    refresh_broad_coverage_ledger(ledger, init_state_count)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def controller_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        suite=args.suite,
        task=args.task,
        rs_idx=args.rs_idx,
        camera_size=args.camera_size,
        horizon=args.horizon,
        seed=args.seed,
        hover_clearance=args.hover_clearance,
        lift_clearance=args.lift_clearance,
        basket_clearance=args.basket_clearance,
        grasp_z_offset=args.grasp_z_offset,
        basket_z_offset=args.basket_z_offset,
        xy_tol=args.xy_tol,
        z_tol=args.z_tol,
        kp=args.kp,
        max_delta=args.max_delta,
        no_retry=args.no_retry,
    )


def get_raw_obs(sr: Any, env: Any) -> dict[str, Any]:
    wrapped = sr.inner_env(env)
    if hasattr(wrapped, "_get_observations"):
        return wrapped._get_observations()
    if hasattr(env, "_get_observations"):
        return env._get_observations()
    raise RuntimeError("Could not read raw LIBERO observations for recording")


def to_uint8_image(raw: Any, camera_size: int) -> np.ndarray:
    image = np.asarray(raw)
    if image.dtype != np.uint8:
        image = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    image = np.ascontiguousarray(image[::-1, ::-1])
    if image.shape != (camera_size, camera_size, 3):
        raise RuntimeError(f"Unexpected image shape {image.shape}; expected {(camera_size, camera_size, 3)}")
    return image


def quat_to_axisangle(quat: np.ndarray) -> np.ndarray:
    try:
        from robosuite.utils.transform_utils import quat2axisangle

        return np.asarray(quat2axisangle(quat), dtype=np.float32)
    except Exception:
        q = np.asarray(quat, dtype=np.float64).copy()
        norm = np.linalg.norm(q)
        if norm == 0:
            return np.zeros(3, dtype=np.float32)
        q /= norm
        xyz = q[:3]
        w = float(np.clip(q[3], -1.0, 1.0))
        angle = 2.0 * math.acos(w)
        scale = math.sin(angle / 2.0)
        if abs(scale) < 1e-8:
            return np.zeros(3, dtype=np.float32)
        return (xyz / scale * angle).astype(np.float32)


def proprio_state(raw_obs: dict[str, Any]) -> np.ndarray:
    eef_pos = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32).reshape(3)
    eef_axisangle = quat_to_axisangle(np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float32)).reshape(3)
    gripper_qpos = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2)
    state = np.concatenate([eef_pos, eef_axisangle, gripper_qpos]).astype(np.float32)
    if state.shape != (8,):
        raise RuntimeError(f"Unexpected state shape {state.shape}; expected (8,)")
    return state


def add_lerobot_frame(
    ds: Any,
    sr: Any,
    env: Any,
    action: np.ndarray,
    task: str,
    camera_size: int,
) -> None:
    raw_obs = get_raw_obs(sr, env)
    ds.add_frame(
        {
            "observation.images.image": to_uint8_image(raw_obs["agentview_image"], camera_size),
            "observation.images.image2": to_uint8_image(raw_obs["robot0_eye_in_hand_image"], camera_size),
            "observation.state": proprio_state(raw_obs),
            "action": np.asarray(action, dtype=np.float32).reshape(7),
            "task": task,
        }
    )


def rollout_and_record(
    ds: Any,
    sr: Any,
    env: Any,
    init_state: np.ndarray,
    cargs: SimpleNamespace,
    task: str,
) -> dict[str, Any]:
    env.reset()
    env.set_init_state(init_state)
    sim = sr.get_sim(env)
    sr.sim_forward(sim)
    model, data = sr.get_model_data(sim)

    target_body_id, target_body_name = sr.find_target_body(model, cargs.rs_idx)
    basket_pos, basket_name = sr.get_basket_pose(env, sim)
    eef_site_id, eef_site_name = sr.get_eef_site(env, model)
    target_start_z = float(data.body_xpos[target_body_id][2])

    phase = "HOVER"
    phase_step = 0
    retries = 0
    success = False
    saved_frames = 0
    last_action = np.zeros(7, dtype=np.float32)
    prev_phase = phase
    phase_history: list[list[Any]] = [[phase, 0]]
    phase_timeouts = {
        "HOVER": 80,
        "ALIGN_XY": 60,
        "DESCEND": 70,
        "GRASP": 35,
        "LIFT": 90,
        "TRANSPORT": 150,
        "LOWER": 80,
        "RELEASE": 45,
        "RETREAT": 70,
    }

    for step in range(cargs.horizon):
        sim = sr.get_sim(env)
        sr.sim_forward(sim)
        model, data = sr.get_model_data(sim)
        target_pos = np.array(data.body_xpos[target_body_id], dtype=float)
        basket_pos, _ = sr.get_basket_pose(env, sim)
        eef_pos = np.array(data.site_xpos[eef_site_id], dtype=float)

        if sr.check_success(env):
            success = True
            break

        phase_target_pos = target_pos.copy()
        if phase == "LIFT":
            phase_target_pos[2] = target_start_z
        target_xyz = sr.phase_target(phase, phase_target_pos, basket_pos, cargs)
        gripper = sr.OPEN_GRIPPER if phase in {"HOVER", "ALIGN_XY", "DESCEND"} else sr.CLOSE_GRIPPER
        if phase in {"RELEASE", "RETREAT"}:
            gripper = sr.OPEN_GRIPPER

        action = sr.p_control_action(eef_pos, target_xyz, cargs, gripper)
        add_lerobot_frame(ds, sr, env, action, task, cargs.camera_size)
        saved_frames += 1
        last_action = action
        env.step(action)
        phase_step += 1

        timed_out = phase_step >= phase_timeouts[phase]
        if phase == "HOVER" and (sr.reached(eef_pos, target_xyz, cargs, xy_tol=0.045) or timed_out):
            phase, phase_step = "ALIGN_XY", 0
        elif phase == "ALIGN_XY" and (np.linalg.norm(eef_pos[:2] - target_xyz[:2]) <= cargs.xy_tol or timed_out):
            phase, phase_step = "DESCEND", 0
        elif phase == "DESCEND" and (sr.reached(eef_pos, target_xyz, cargs) or timed_out):
            phase, phase_step = "GRASP", 0
        elif phase == "GRASP" and timed_out:
            phase, phase_step = "LIFT", 0
        elif phase == "LIFT" and (sr.reached(eef_pos, target_xyz, cargs, xy_tol=0.045) or timed_out):
            lifted = float(target_pos[2]) >= target_start_z + 0.035
            if (not lifted) and (not cargs.no_retry) and retries < 1:
                retries += 1
                phase, phase_step = "HOVER", 0
                for _ in range(12):
                    retry_action = sr.make_action(np.zeros(3), sr.OPEN_GRIPPER)
                    add_lerobot_frame(ds, sr, env, retry_action, task, cargs.camera_size)
                    saved_frames += 1
                    env.step(retry_action)
                continue
            phase, phase_step = "TRANSPORT", 0
        elif phase == "TRANSPORT":
            dropped = float(target_pos[2]) < target_start_z + 0.02
            if dropped and (not cargs.no_retry) and retries < 2:
                retries += 1
                phase, phase_step = "HOVER", 0
                for _ in range(12):
                    retry_action = sr.make_action(np.zeros(3), sr.OPEN_GRIPPER)
                    add_lerobot_frame(ds, sr, env, retry_action, task, cargs.camera_size)
                    saved_frames += 1
                    env.step(retry_action)
                continue
            if sr.reached(eef_pos, target_xyz, cargs, xy_tol=0.030) or timed_out:
                phase, phase_step = "LOWER", 0
        elif phase == "LOWER" and (sr.reached(eef_pos, target_xyz, cargs, xy_tol=0.030) or timed_out):
            phase, phase_step = "RELEASE", 0
        elif phase == "RELEASE" and timed_out:
            phase, phase_step = "RETREAT", 0
        elif phase == "RETREAT" and (sr.check_success(env) or timed_out):
            success = sr.check_success(env)
            break

        if phase != prev_phase:
            phase_history.append([phase, step])
            prev_phase = phase
    else:
        success = sr.check_success(env)
        step = cargs.horizon - 1

    return {
        "success": bool(success),
        "steps": int(step + 1),
        "saved_frames": int(saved_frames),
        "retries": int(retries),
        "target_body": target_body_name,
        "basket": basket_name,
        "eef_site": eef_site_name,
        "last_action": [float(x) for x in last_action],
        "phase_history": phase_history,
    }


def set_shift_env(sr: Any, dx: float, dy: float, task: int, rs_idx: int) -> None:
    os.environ["RS_DX"] = str(sr.as_float(dx))
    os.environ["RS_DY"] = str(sr.as_float(dy))
    os.environ["RS_TASK"] = str(task)
    os.environ["RS_IDX"] = str(rs_idx)


def main() -> None:
    args = parse_args()
    if args.camera_size != 256 or not math.isclose(args.fps, 10.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("HuggingFaceVLA/libero schema requires camera-size=256 and fps=10.0")

    root = Path(args.root)
    if root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{root} exists; pass --overwrite to replace it")
        shutil.rmtree(root)
    root.parent.mkdir(parents=True, exist_ok=True)

    verify_schema_info(args)

    sr = load_scripted_reference()
    cargs = controller_args(args)
    schedule = (
        build_schedule(sr, args.arm, args.episodes)
        if args.arm == "curated"
        else broad_cells(sr)
    )

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=int(args.fps) if float(args.fps).is_integer() else args.fps,
        root=root,
        robot_type="panda",
        features=lerobot_features(),
    )

    manifest_path = root / "meta" / "rs_cells.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = root / "meta" / "rs_cells_summary.json"
    coverage_path = root / "meta" / "broad_coverage_ledger.json"

    rows: list[dict[str, Any]] = []
    env = None
    current_cell: tuple[float, float] | None = None
    language = ""
    bddl = ""
    init_states: np.ndarray | None = None
    schedule_index = 0
    broad_init_state_count: int | None = None
    coverage_ledger = (
        new_broad_coverage_ledger(args, sr, schedule)
        if args.arm == "broad"
        else None
    )
    attempted_by_cell: dict[str, set[int]] = {
        coverage_cell_key(sr, dx, dy): set() for dx, dy in schedule
    } if args.arm == "broad" else {}
    if coverage_ledger is not None:
        write_broad_coverage_ledger(coverage_path, coverage_ledger, broad_init_state_count)

    finalize_attempted = False
    active_draw: dict[str, Any] | None = None
    try:
        with manifest_path.open("w", encoding="utf-8") as manifest:
            while len(rows) < args.episodes:
                if args.arm == "curated":
                    if schedule_index >= len(schedule):
                        raise RuntimeError(
                            "CURATED_SCHEDULE_UNDERFLOW "
                            f"requested={args.episodes} recorded={len(rows)}"
                        )
                    candidate_index = schedule_index
                    dx, dy = schedule[schedule_index]
                    schedule_index += 1
                else:
                    assert coverage_ledger is not None
                    if broad_init_state_count is not None and all(
                        len(indices) >= broad_init_state_count
                        for indices in attempted_by_cell.values()
                    ):
                        coverage_ledger["complete"] = False
                        coverage_ledger["failure"] = (
                            "reachable (cell, init) pool exhausted before the "
                            "requested episode count was reached"
                        )
                        raise RuntimeError(
                            "BROAD_REFERENCE_POOL_EXHAUSTED "
                            f"requested={args.episodes} recorded={len(rows)} "
                            f"ledger={coverage_path}"
                        )

                    while True:
                        candidate_index = schedule_index
                        dx, dy = schedule[candidate_index % len(schedule)]
                        schedule_index += 1
                        key = coverage_cell_key(sr, dx, dy)
                        if (
                            broad_init_state_count is None
                            or len(attempted_by_cell[key]) < broad_init_state_count
                        ):
                            break

                cell = (float(dx), float(dy))
                if cell != current_cell:
                    if env is not None:
                        env.close()
                    set_shift_env(sr, dx, dy, args.task, args.rs_idx)
                    env, language, init_states, bddl = sr.load_task_and_states(cargs)
                    current_cell = cell
                    print(
                        "RECORD_CELL_START "
                        f"arm={args.arm} task={args.task} dx={dx:.2f} dy={dy:.2f} lang={language!r}",
                        flush=True,
                    )

                assert env is not None and init_states is not None
                if args.arm == "broad":
                    if broad_init_state_count is None:
                        broad_init_state_count = len(init_states)
                        write_broad_coverage_ledger(
                            coverage_path, coverage_ledger, broad_init_state_count
                        )
                    elif len(init_states) != broad_init_state_count:
                        raise RuntimeError(
                            "BROAD_INIT_POOL_MISMATCH "
                            f"expected={broad_init_state_count} actual={len(init_states)} "
                            f"dx={dx} dy={dy}"
                        )
                    key = coverage_cell_key(sr, dx, dy)
                    init_indices = available_broad_init_indices(
                        candidate_index,
                        broad_init_state_count,
                        attempted_by_cell[key],
                        args.max_attempts,
                    )
                    if not init_indices:
                        continue
                else:
                    init_indices = [
                        (candidate_index + attempt * RETRY_INIT_STRIDE) % len(init_states)
                        for attempt in range(max(1, args.max_attempts))
                    ]

                # Failed draws never enter the dataset. Broad consumes each
                # (cell, init) state at most once and ledgers every rejected draw;
                # curated retains its original fail-closed behavior.
                result: dict[str, Any] | None = None
                accepted = False
                init_indices_tried: list[int] = []
                for attempt, init_index in enumerate(init_indices, start=1):
                    active_draw = {
                        "candidate_index": int(candidate_index),
                        "dataset_episode_index": len(rows),
                        "dx": sr.as_float(dx),
                        "dy": sr.as_float(dy),
                        "init_index": int(init_index),
                    }
                    result = rollout_and_record(
                        ds, sr, env, init_states[init_index], cargs, language
                    )
                    init_indices_tried.append(int(init_index))
                    accepted = bool(result["success"] or args.allow_failures)
                    if coverage_ledger is not None:
                        key = coverage_cell_key(sr, dx, dy)
                        cell_coverage = coverage_ledger["cells"][key]
                        attempted_by_cell[key].add(int(init_index))
                        cell_coverage["attempted"] += 1
                        cell_coverage["attempted_init_indices"].append(int(init_index))
                        active_draw["attempt_counted"] = True
                    if accepted:
                        break
                    if coverage_ledger is not None:
                        cell_coverage["skipped"] += 1
                        cell_coverage["skipped_init_indices"].append(int(init_index))
                    active_draw = None
                    print(
                        f"RECORD_RETRY arm={args.arm} episode={len(rows)} "
                        f"candidate={candidate_index} attempt={attempt} "
                        f"dx={dx} dy={dy} init_index={init_index}",
                        flush=True,
                    )
                    if hasattr(ds, "clear_episode_buffer"):
                        ds.clear_episode_buffer()
                    elif args.arm == "broad":
                        raise RuntimeError(
                            "BROAD_BUFFER_CLEAR_UNAVAILABLE: failed frames cannot "
                            "be safely discarded before continuing"
                        )

                assert result is not None
                if not accepted and args.arm == "broad":
                    assert coverage_ledger is not None
                    cell_coverage["retry_exhaustions"] += 1
                    coverage_ledger["retry_exhaustions"].append(
                        {
                            "candidate_index": int(candidate_index),
                            "dataset_episode_index": len(rows),
                            "dx": sr.as_float(dx),
                            "dy": sr.as_float(dy),
                            "init_indices_tried": init_indices_tried,
                        }
                    )
                    write_broad_coverage_ledger(
                        coverage_path, coverage_ledger, broad_init_state_count
                    )
                    print(
                        "RECORD_EPISODE_SKIPPED "
                        f"arm=broad candidate={candidate_index} episode={len(rows)} "
                        f"cell=({sr.as_float(dx)},{sr.as_float(dy)}) "
                        f"init_indices_tried={init_indices_tried} "
                        f"recorded={len(rows)} requested={args.episodes}",
                        flush=True,
                    )
                    continue
                if not accepted:
                    raise RuntimeError(
                        "REFERENCE_DEMO_FAILURE "
                        f"arm={args.arm} episode={len(rows)} dx={dx} dy={dy} "
                        f"init_index={init_index} result={result}"
                    )

                ds.save_episode()
                dataset_episode_index = len(rows)
                if coverage_ledger is not None:
                    cell_coverage["recorded"] += 1
                    cell_coverage["recorded_init_indices"].append(int(init_index))
                    active_draw = None
                    write_broad_coverage_ledger(
                        coverage_path, coverage_ledger, broad_init_state_count
                    )
                row = {
                    "arm": args.arm,
                    "dataset_episode_index": dataset_episode_index,
                    "task": args.task,
                    "dx": sr.as_float(dx),
                    "dy": sr.as_float(dy),
                    "init_index": int(init_index),
                    "language": language,
                    "bddl": bddl,
                    **result,
                }
                manifest.write(json.dumps(row, sort_keys=True) + "\n")
                manifest.flush()
                rows.append(row)
                print(
                    "RECORD_EPISODE_DONE "
                    f"arm={args.arm} episode={dataset_episode_index} "
                    f"dx={dx:.2f} dy={dy:.2f} "
                    f"success={result['success']} frames={result['saved_frames']}",
                    flush=True,
                )
        finalize_attempted = True
        ds.finalize()
    except Exception as exc:
        if coverage_ledger is not None:
            coverage_ledger["complete"] = False
            coverage_ledger.setdefault(
                "failure", f"{type(exc).__name__}: {exc}"
            )
            if active_draw is not None:
                key = coverage_cell_key(
                    sr, active_draw["dx"], active_draw["dy"]
                )
                cell_coverage = coverage_ledger["cells"][key]
                init_index = int(active_draw["init_index"])
                if not active_draw.get("attempt_counted", False):
                    attempted_by_cell[key].add(init_index)
                    cell_coverage["attempted"] += 1
                    cell_coverage["attempted_init_indices"].append(init_index)
                cell_coverage["aborted"] += 1
                cell_coverage["aborted_init_indices"].append(init_index)
                coverage_ledger["aborted_draw"] = {
                    field: value
                    for field, value in active_draw.items()
                    if field != "attempt_counted"
                }
            write_broad_coverage_ledger(
                coverage_path, coverage_ledger, broad_init_state_count
            )
            print(
                "BROAD_COVERAGE_LEDGER "
                + json.dumps(coverage_ledger, sort_keys=True),
                flush=True,
            )
        if hasattr(ds, "has_pending_frames") and ds.has_pending_frames():
            if not hasattr(ds, "clear_episode_buffer"):
                print("DATASET_PENDING_FRAMES_NOT_CLEARED", flush=True)
            else:
                ds.clear_episode_buffer()
        if not finalize_attempted:
            finalize_attempted = True
            try:
                ds.finalize()
            except Exception as finalize_error:
                print(
                    f"DATASET_FINALIZE_ERROR error={finalize_error!r}",
                    flush=True,
                )
        raise
    finally:
        if env is not None:
            env.close()

    if coverage_ledger is not None:
        coverage_ledger["complete"] = len(rows) == args.episodes
        coverage_ledger.pop("failure", None)
        write_broad_coverage_ledger(
            coverage_path, coverage_ledger, broad_init_state_count
        )
        print(
            "BROAD_COVERAGE_LEDGER_DONE "
            f"path={coverage_path} attempted={coverage_ledger['attempted']} "
            f"recorded={coverage_ledger['recorded']} skipped={coverage_ledger['skipped']}",
            flush=True,
        )

    cell_counts: dict[str, int] = {}
    for row in rows:
        key = f"{row['dx']},{row['dy']}"
        cell_counts[key] = cell_counts.get(key, 0) + 1
    summary = {
        "arm": args.arm,
        "episodes": len(rows),
        "successes": int(sum(bool(row["success"]) for row in rows)),
        "repo_id": args.repo_id,
        "root": str(root),
        "manifest": str(manifest_path),
        "cell_counts": cell_counts,
        "schema_features": OFFICIAL_SCHEMA_FEATURES,
    }
    if coverage_ledger is not None:
        summary["coverage_ledger"] = str(coverage_path)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "RECORD_REFERENCE_DEMOS_DONE "
        f"arm={args.arm} episodes={summary['episodes']} successes={summary['successes']} "
        f"root={root} manifest={manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
