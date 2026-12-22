"""Scripted controller with access to the simulator state for LIBERO-Object.

It moves the end effector and the gripper through fixed phases (hover, align, descend, grasp, lift,
transport, lower, release, retreat) using the true object and basket poses, and is used to check that translated placements
can be solved.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


DX_GRID = [-0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12]
DY_GRID = [-0.08, 0.0, 0.08]

OSC_POS_OUTPUT_MAX = 0.05
OSC_ROT_OUTPUT_MAX = 0.5
OPEN_GRIPPER = -1.0
CLOSE_GRIPPER = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the privileged OSC scripted reference on LIBERO object shifts."
    )
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--episodes-per-cell", type=int, default=15)
    parser.add_argument("--rs-idx", type=int, default=10)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--camera-size", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hover-clearance", type=float, default=0.16)
    parser.add_argument("--lift-clearance", type=float, default=0.18)
    parser.add_argument("--basket-clearance", type=float, default=0.20)
    parser.add_argument("--grasp-z-offset", type=float, default=0.025)
    parser.add_argument("--basket-z-offset", type=float, default=0.080)
    parser.add_argument("--xy-tol", type=float, default=0.018)
    parser.add_argument("--z-tol", type=float, default=0.018)
    parser.add_argument("--kp", type=float, default=1.6)
    parser.add_argument("--max-delta", type=float, default=0.045)
    parser.add_argument("--no-retry", action="store_true")
    parser.add_argument("--debug-render", action="store_true",
                        help="render 3 episodes at diagnostic cells with filmstrips instead of the full sweep")
    return parser.parse_args()


def as_float(value: float) -> float:
    return float(f"{value:.10g}")


def call_or_value(obj: Any) -> Any:
    return obj() if callable(obj) else obj


def inner_env(env: Any) -> Any:
    return getattr(env, "env", env)


def get_sim(env: Any) -> Any:
    wrapped = inner_env(env)
    if hasattr(wrapped, "sim"):
        return call_or_value(wrapped.sim)
    return call_or_value(env.sim)


def get_model_data(sim: Any) -> tuple[Any, Any]:
    model = getattr(sim, "model", None)
    if model is None:
        model = getattr(sim, "_model", None)
    model = call_or_value(model)

    data = getattr(sim, "data", None)
    if data is None:
        data = getattr(sim, "_data", None)
    data = call_or_value(data)

    if model is None or data is None:
        raise RuntimeError("Could not resolve MuJoCo model/data from LIBERO sim")
    return model, data


def sim_forward(sim: Any) -> None:
    forward = getattr(sim, "forward", None)
    if callable(forward):
        forward()
        return
    try:
        import mujoco

        model, data = get_model_data(sim)
        mujoco.mj_forward(getattr(model, "_model", model), getattr(data, "_data", data))
    except Exception:
        return


def id_to_name(model: Any, kind: str, idx: int) -> str | None:
    method = getattr(model, f"{kind}_id2name", None)
    if callable(method):
        return method(idx)
    try:
        import mujoco

        objtype = {
            "body": mujoco.mjtObj.mjOBJ_BODY,
            "joint": mujoco.mjtObj.mjOBJ_JOINT,
            "site": mujoco.mjtObj.mjOBJ_SITE,
        }[kind]
        return mujoco.mj_id2name(getattr(model, "_model", model), objtype, idx)
    except Exception:
        return None


def body_id_from_name(model: Any, name: str) -> int | None:
    method = getattr(model, "body_name2id", None)
    if callable(method):
        try:
            return int(method(name))
        except Exception:
            return None
    try:
        import mujoco

        bid = mujoco.mj_name2id(getattr(model, "_model", model), mujoco.mjtObj.mjOBJ_BODY, name)
        return int(bid) if bid >= 0 else None
    except Exception:
        return None


def site_id_from_name(model: Any, name: str) -> int | None:
    method = getattr(model, "site_name2id", None)
    if callable(method):
        try:
            return int(method(name))
        except Exception:
            return None
    try:
        import mujoco

        sid = mujoco.mj_name2id(getattr(model, "_model", model), mujoco.mjtObj.mjOBJ_SITE, name)
        return int(sid) if sid >= 0 else None
    except Exception:
        return None


def find_target_body(model: Any, rs_idx: int) -> tuple[int, str]:
    free_joint_candidates: list[tuple[int, int, str]] = []
    for joint_id in range(int(model.njnt)):
        if int(model.jnt_type[joint_id]) != 0:
            continue
        qpos_addr = int(model.jnt_qposadr[joint_id])
        joint_name = id_to_name(model, "joint", joint_id) or f"joint_{joint_id}"
        free_joint_candidates.append((qpos_addr, joint_id, joint_name))
        if qpos_addr == rs_idx:
            body_id = int(model.jnt_bodyid[joint_id])
            body_name = id_to_name(model, "body", body_id) or f"body_{body_id}"
            return body_id, body_name

    if not free_joint_candidates:
        raise RuntimeError("No free joints found for target-object lookup")

    qpos_addr, joint_id, _ = sorted(free_joint_candidates, key=lambda x: x[0])[0]
    body_id = int(model.jnt_bodyid[joint_id])
    body_name = id_to_name(model, "body", body_id) or f"body_{body_id}"
    print(
        f"REFERENCE_WARN target qpos addr {rs_idx} not found; "
        f"using first free joint at qpos addr {qpos_addr}: {body_name}",
        flush=True,
    )
    return body_id, body_name


def find_pose_by_keywords(model: Any, data: Any, keywords: tuple[str, ...]) -> tuple[np.ndarray, str]:
    lowered = tuple(k.lower() for k in keywords)
    for body_id in range(int(model.nbody)):
        name = id_to_name(model, "body", body_id)
        if name and any(k in name.lower() for k in lowered):
            return np.array(data.body_xpos[body_id], dtype=float), name

    for site_id in range(int(model.nsite)):
        name = id_to_name(model, "site", site_id)
        if name and any(k in name.lower() for k in lowered):
            return np.array(data.site_xpos[site_id], dtype=float), name

    raise RuntimeError(f"Could not find pose for any of: {keywords}")


def get_basket_pose(env: Any, sim: Any) -> tuple[np.ndarray, str]:
    model, data = get_model_data(sim)
    try:
        return find_pose_by_keywords(
            model,
            data,
            ("basket", "container", "bin", "bowl", "plate"),
        )
    except RuntimeError:
        wrapped = inner_env(env)
        for attr in ("fixtures_dict", "objects_dict", "object_sites_dict"):
            for name, obj in getattr(wrapped, attr, {}).items():
                if any(k in name.lower() for k in ("basket", "container", "bin", "bowl", "plate")):
                    root_body = getattr(obj, "root_body", None)
                    if root_body:
                        body_id = body_id_from_name(model, root_body)
                        if body_id is not None:
                            return np.array(data.body_xpos[body_id], dtype=float), root_body
        raise


def get_eef_site(env: Any, model: Any) -> tuple[int, str]:
    robot = inner_env(env).robots[0]
    site_id = getattr(robot, "eef_site_id", None)
    site_name = None
    if site_id is not None:
        site_name = id_to_name(model, "site", int(site_id))
        return int(site_id), site_name or f"site_{site_id}"

    site_name = robot.gripper.important_sites["grip_site"]
    resolved = site_id_from_name(model, site_name)
    if resolved is None:
        resolved = site_id_from_name(model, f"gripper0_{site_name}")
    if resolved is None:
        raise RuntimeError(f"Could not resolve EEF grip site {site_name}")
    return resolved, id_to_name(model, "site", resolved) or site_name


def check_success(env: Any) -> bool:
    if hasattr(env, "check_success") and callable(env.check_success):
        return bool(env.check_success())
    wrapped = inner_env(env)
    if hasattr(wrapped, "_check_success") and callable(wrapped._check_success):
        return bool(wrapped._check_success())
    raise RuntimeError("LIBERO env has neither check_success() nor _check_success()")


def make_action(delta_xyz: np.ndarray, gripper: float) -> np.ndarray:
    action = np.zeros(7, dtype=np.float32)
    action[:3] = np.clip(delta_xyz / OSC_POS_OUTPUT_MAX, -1.0, 1.0)
    action[3:6] = 0.0 / OSC_ROT_OUTPUT_MAX
    action[6] = float(np.clip(gripper, -1.0, 1.0))
    return action


def p_control_action(eef_pos: np.ndarray, target_pos: np.ndarray, args: argparse.Namespace, gripper: float) -> np.ndarray:
    delta = np.clip(args.kp * (target_pos - eef_pos), -args.max_delta, args.max_delta)
    return make_action(delta, gripper)


def reached(eef_pos: np.ndarray, target_pos: np.ndarray, args: argparse.Namespace, xy_tol: float | None = None) -> bool:
    xy_tol = args.xy_tol if xy_tol is None else xy_tol
    xy_ok = np.linalg.norm(eef_pos[:2] - target_pos[:2]) <= xy_tol
    z_ok = abs(float(eef_pos[2] - target_pos[2])) <= args.z_tol
    return bool(xy_ok and z_ok)


def phase_target(
    phase: str,
    target_pos: np.ndarray,
    basket_pos: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    if phase in {"HOVER", "ALIGN_XY"}:
        return np.array(
            [target_pos[0], target_pos[1], target_pos[2] + args.hover_clearance],
            dtype=float,
        )
    if phase == "DESCEND":
        return np.array(
            [target_pos[0], target_pos[1], target_pos[2] + args.grasp_z_offset],
            dtype=float,
        )
    if phase == "GRASP":
        return np.array(
            [target_pos[0], target_pos[1], target_pos[2] + args.grasp_z_offset],
            dtype=float,
        )
    if phase == "LIFT":
        return np.array(
            [target_pos[0], target_pos[1], target_pos[2] + args.lift_clearance],
            dtype=float,
        )
    if phase == "TRANSPORT":
        return np.array(
            [basket_pos[0], basket_pos[1], basket_pos[2] + args.basket_clearance],
            dtype=float,
        )
    if phase in {"LOWER", "RELEASE"}:
        return np.array(
            [basket_pos[0], basket_pos[1], basket_pos[2] + args.basket_z_offset],
            dtype=float,
        )
    if phase == "RETREAT":
        return np.array(
            [basket_pos[0], basket_pos[1], basket_pos[2] + args.basket_clearance + 0.05],
            dtype=float,
        )
    raise ValueError(f"Unknown phase {phase}")


def rollout_episode(env: Any, init_state: np.ndarray, args: argparse.Namespace, frames: list | None = None) -> dict[str, Any]:
    env.reset()
    env.set_init_state(init_state)
    sim = get_sim(env)
    sim_forward(sim)
    model, data = get_model_data(sim)

    target_body_id, target_body_name = find_target_body(model, args.rs_idx)
    basket_pos, basket_name = get_basket_pose(env, sim)
    eef_site_id, eef_site_name = get_eef_site(env, model)
    target_start_z = float(data.body_xpos[target_body_id][2])

    phase = "HOVER"
    phase_step = 0
    retries = 0
    success = False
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

    for step in range(args.horizon):
        sim = get_sim(env)
        sim_forward(sim)
        model, data = get_model_data(sim)
        target_pos = np.array(data.body_xpos[target_body_id], dtype=float)
        basket_pos, _ = get_basket_pose(env, sim)
        eef_pos = np.array(data.site_xpos[eef_site_id], dtype=float)

        if check_success(env):
            success = True
            break

        phase_target_pos = target_pos.copy()
        if phase == "LIFT":
            phase_target_pos[2] = target_start_z
        target_xyz = phase_target(phase, phase_target_pos, basket_pos, args)
        gripper = OPEN_GRIPPER if phase in {"HOVER", "ALIGN_XY", "DESCEND"} else CLOSE_GRIPPER
        if phase in {"RELEASE", "RETREAT"}:
            gripper = OPEN_GRIPPER

        action = p_control_action(eef_pos, target_xyz, args, gripper)
        last_action = action
        step_ret = env.step(action)
        if frames is not None and step % 20 == 0:
            try:
                obs0 = step_ret[0] if isinstance(step_ret, (tuple, list)) else step_ret
                img = obs0.get("agentview_image") if hasattr(obs0, "get") else None
                if img is not None:
                    im = np.asarray(img)
                    if im.dtype != np.uint8:
                        im = (np.clip(im, 0, 1) * 255).astype(np.uint8)
                    frames.append(im[::-1].copy())
            except Exception:
                pass
        phase_step += 1

        timed_out = phase_step >= phase_timeouts[phase]
        if phase == "HOVER" and (reached(eef_pos, target_xyz, args, xy_tol=0.045) or timed_out):
            phase, phase_step = "ALIGN_XY", 0
        elif phase == "ALIGN_XY" and (np.linalg.norm(eef_pos[:2] - target_xyz[:2]) <= args.xy_tol or timed_out):
            phase, phase_step = "DESCEND", 0
        elif phase == "DESCEND" and (reached(eef_pos, target_xyz, args) or timed_out):
            phase, phase_step = "GRASP", 0
        elif phase == "GRASP" and timed_out:
            phase, phase_step = "LIFT", 0
        elif phase == "LIFT" and (reached(eef_pos, target_xyz, args, xy_tol=0.045) or timed_out):
            lifted = float(target_pos[2]) >= target_start_z + 0.035
            if (not lifted) and (not args.no_retry) and retries < 1:
                retries += 1
                phase, phase_step = "HOVER", 0
                for _ in range(12):
                    env.step(make_action(np.zeros(3), OPEN_GRIPPER))
                continue
            phase, phase_step = "TRANSPORT", 0
        elif phase == "TRANSPORT":
            # mid-transport drop detection (the dominant failure mode per debug-render
            # 2026-07-03: grasp+lift succeed, can slips during transport) -> re-grasp.
            dropped = float(target_pos[2]) < target_start_z + 0.02
            if dropped and (not args.no_retry) and retries < 2:
                retries += 1
                phase, phase_step = "HOVER", 0
                for _ in range(12):
                    env.step(make_action(np.zeros(3), OPEN_GRIPPER))
                continue
            if reached(eef_pos, target_xyz, args, xy_tol=0.030) or timed_out:
                phase, phase_step = "LOWER", 0
        elif phase == "LOWER" and (reached(eef_pos, target_xyz, args, xy_tol=0.030) or timed_out):
            phase, phase_step = "RELEASE", 0
        elif phase == "RELEASE" and timed_out:
            phase, phase_step = "RETREAT", 0
        elif phase == "RETREAT" and (check_success(env) or timed_out):
            success = check_success(env)
            break

        if phase != prev_phase:
            phase_history.append([phase, step])
            prev_phase = phase

    else:
        success = check_success(env)
        step = args.horizon - 1

    return {
        "success": bool(success),
        "steps": int(step + 1),
        "retries": int(retries),
        "target_body": target_body_name,
        "basket": basket_name,
        "eef_site": eef_site_name,
        "last_action": [float(x) for x in last_action],
        "phase_history": phase_history,
    }


def load_task_and_states(args: argparse.Namespace) -> tuple[Any, str, np.ndarray, str]:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    import lerobot.envs.libero as lerobot_libero

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    init_states = np.asarray(lerobot_libero.get_task_init_states(suite, args.task))
    if init_states.ndim != 2 or len(init_states) == 0:
        raise RuntimeError(f"Unexpected init_states shape: {init_states.shape}")

    env = OffScreenRenderEnv(
        bddl_file_name=bddl,
        camera_heights=args.camera_size,
        camera_widths=args.camera_size,
    )
    env.seed(args.seed)
    env.reset()
    return env, task.language, init_states, bddl


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    if args.debug_render:
        from PIL import Image

        cells = [(0.0, 0.0), (0.04, 0.0), (0.0, 0.08), (0.12, 0.0)]
        outdir = Path("figures_render/behavior")
        outdir.mkdir(parents=True, exist_ok=True)
        for dx, dy in cells:
            os.environ["RS_DX"] = str(as_float(dx))
            os.environ["RS_DY"] = str(as_float(dy))
            os.environ["RS_TASK"] = str(args.task)
            os.environ["RS_IDX"] = str(args.rs_idx)
            env, language, init_states, bddl = load_task_and_states(args)
            for ep in range(3):
                frames: list = []
                result = rollout_episode(env, init_states[ep % len(init_states)], args, frames=frames)
                if frames:
                    strip = np.concatenate(frames[:14], axis=1)
                    tag = "OK" if result["success"] else "FAIL"
                    Image.fromarray(strip).save(outdir / f"ref_debug_dx{dx}_dy{dy}_ep{ep}_{tag}.png")
                print(
                    f"REF_DEBUG cell=({dx},{dy}) ep={ep} success={result['success']} "
                    f"steps={result['steps']} phases={result['phase_history']}",
                    flush=True,
                )
            env.close()
        print("REF_DEBUG_DONE", flush=True)
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    episode_path = output_dir / f"reference_episodes_task{args.task}.jsonl"
    map_path = output_dir / f"rs_reference_map_task{args.task}.json"

    rows: list[dict[str, Any]] = []
    with episode_path.open("w", encoding="utf-8") as ep_f:
        for dx in DX_GRID:
            for dy in DY_GRID:
                os.environ["RS_DX"] = str(as_float(dx))
                os.environ["RS_DY"] = str(as_float(dy))
                os.environ["RS_TASK"] = str(args.task)
                os.environ["RS_IDX"] = str(args.rs_idx)

                env, language, init_states, bddl = load_task_and_states(args)
                print(
                    "REFERENCE_CELL_START "
                    f"task={args.task} dx={dx:.2f} dy={dy:.2f} "
                    f"n={args.episodes_per_cell} lang={language!r} bddl={bddl}",
                    flush=True,
                )

                successes = 0
                for episode in range(args.episodes_per_cell):
                    init_index = episode % len(init_states)
                    result = rollout_episode(env, init_states[init_index], args)
                    successes += int(result["success"])
                    episode_row = {
                        "task": args.task,
                        "dx": as_float(dx),
                        "dy": as_float(dy),
                        "episode": episode,
                        "init_index": init_index,
                        **result,
                    }
                    ep_f.write(json.dumps(episode_row, sort_keys=True) + "\n")
                    ep_f.flush()

                env.close()
                success_rate = successes / float(args.episodes_per_cell)
                cell = {
                    "dx": as_float(dx),
                    "dy": as_float(dy),
                    "success": success_rate,
                    "n": args.episodes_per_cell,
                }
                rows.append(cell)
                map_path.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
                print(
                    "REFERENCE_CELL_DONE "
                    f"task={args.task} dx={dx:.2f} dy={dy:.2f} "
                    f"success={success_rate:.3f} n={args.episodes_per_cell}",
                    flush=True,
                )

    print(
        f"REFERENCE_DONE task={args.task} cells={len(rows)} "
        f"map={map_path} episodes={episode_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
