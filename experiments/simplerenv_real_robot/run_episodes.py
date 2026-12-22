#!/usr/bin/env python3
"""Run episodes of the SimplerEnv real-robot-ordering experiment.

The parent process reads the episode list, selects a stage (``parity``,
``reference``, ``field`` or ``all``) and optionally a slice of it, and starts
one worker process per run of consecutive episodes that share a policy, policy
seed and environment configuration. Each worker imports the simulator and the
policy, builds the environment once, runs its episodes and appends one JSON
record per episode to ``results.jsonl`` in the output directory. Episodes that
already have a record are skipped, so an interrupted run resumes where it
stopped. When every selected episode has a record the parent also writes
``results.json`` with all records in episode-list order.

``--dry-run`` lists the selected episodes and worker groups without importing
the simulator. ``--verify-checkpoints`` additionally checks the SHA256 of each
checkpoint tree, snapshot tree and controller source against
``checkpoint_hashes.json`` before use.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable, Mapping

from common import (
    PINNED_OCTO_HF_REVISION,
    ContractError,
    atomic_write_json,
    is_sha256,
    load_json_strict,
    sha256_artifact_tree,
    sha256_checkpoint_tree,
    sha256_file,
    sha256_json,
)
from episodes import EPISODE_LIST_PATH, STAGES, episodes_for_stage, load_episode_list


HERE = Path(__file__).resolve().parent
DEFAULT_REFERENCE_CONTROLLER = HERE / "reference" / "scripted_reference.py"
DEFAULT_CHECKPOINT_HASHES = HERE / "checkpoint_hashes.json"

ENV_NAME = "GraspSingleOpenedCokeCanInScene-v0"
SCENE_NAME = "google_pick_coke_can_1_v4"
ROBOT_NAME = "google_robot_static"
ROBOT_INIT_XY = (0.35, 0.20)
ROBOT_INIT_QUAT_WXYZ = (0.0, 0.0, 0.0, 1.0)
DEFAULT_RGB_OVERLAY = (
    "ManiSkill2_real2sim/data/real_inpainting/"
    "google_coke_can_real_eval_1.png"
)
EXIT_WORKER_FAILED = 76

RT1_POLICIES = {
    "rt1_begin",
    "rt1_15pct",
    "rt1_converged",
    "rt1_x",
}
OCTO_POLICY = "octo_base"
REFERENCE_POLICY = "scripted_reference"
OCTO_EPISODE_RNG_DOMAIN = "octo-policy-episode-rng-v1"
OCTO_EPISODE_RNG_MASK = 0x7FFFFFFF
URDF_VERSION_BY_ID = {
    "None": "",
    "recolor_tabletop_1": "recolor_tabletop_visual_matching_1",
    "recolor_tabletop_2": "recolor_tabletop_visual_matching_2",
    "recolor_cabinet_1": "recolor_cabinet_visual_matching_1",
}


def octo_episode_rng_key(stratum_seed: int, episode_id: str) -> int:
    """Derive one order-independent JAX seed for an Octo episode.

    The canonical preimage is the UTF-8 RFC-8785-compatible JSON array
    ``["octo-policy-episode-rng-v1", stratum_seed, episode_id]``. Hash it with
    SHA256, interpret the first eight digest hex characters as an unsigned
    integer, and mask to 31 bits so the result is accepted as a nonnegative
    scalar seed by the pinned JAX runtime.
    """

    if isinstance(stratum_seed, bool) or not isinstance(stratum_seed, int):
        raise ContractError("Octo stratum seed must be an integer")
    if not is_sha256(episode_id):
        raise ContractError("Octo episode identity must be a lowercase SHA256")
    digest = sha256_json(
        [OCTO_EPISODE_RNG_DOMAIN, stratum_seed, episode_id]
    )
    return int(digest[:8], 16) & OCTO_EPISODE_RNG_MASK


class InfraRefusal(ContractError):
    """The simulator or policy environment is not in the required state."""


def _group_key(episode: Mapping[str, Any]) -> tuple[Any, ...]:
    """Fields that require one policy instance and one environment build."""

    return (
        episode["policy_id"],
        episode["policy_rng_seed"],
        episode["orientation"],
        episode["urdf_id"],
        episode["control_freq"],
        episode["sim_freq"],
        episode["max_episode_steps"],
    )


def contiguous_groups(
    episodes: Iterable[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    for episode in episodes:
        if not groups or _group_key(groups[-1][0]) != _group_key(episode):
            groups.append([])
        groups[-1].append(episode)
    return groups


def _verify_tree(label: str, measured_sha256: str, declared_sha256: Any) -> None:
    if not is_sha256(declared_sha256):
        raise ContractError(f"{label}: checkpoint_hashes.json has no SHA256 for it")
    if measured_sha256 != declared_sha256:
        raise ContractError(
            f"{label} SHA256 mismatch: measured {measured_sha256}, "
            f"declared {declared_sha256}"
        )


def _class_source_sha256(controller_class: type[Any]) -> tuple[Path, str]:
    source = inspect.getsourcefile(controller_class)
    if source is None:
        raise ContractError(
            f"cannot resolve loaded source for {controller_class.__qualname__}"
        )
    source_path = Path(source).resolve(strict=True)
    return source_path, sha256_file(source_path)


def _load_reference_class(path: Path) -> type[Any]:
    """Import ``ScriptedCokeCanReference`` from the scripted-reference source file."""

    if not path.is_file():
        raise FileNotFoundError(f"reference controller missing: {path}")
    source_path = path.resolve(strict=True)
    directory = str(source_path.parent)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    loaded = __import__(source_path.stem)
    controller = getattr(loaded, "ScriptedCokeCanReference", None)
    if controller is None:
        raise RuntimeError("reference controller lacks ScriptedCokeCanReference")
    return controller


def _configure_tensorflow(memory_limit_mb: int) -> None:
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=memory_limit_mb)],
        )


def _new_octo_inference(
    octo_class: Any,
    loaded_model: Any,
    episode: Mapping[str, Any],
) -> Any:
    """Create only the lightweight mutable wrapper for one Octo episode."""

    return octo_class(
        model=loaded_model,
        policy_setup="google_robot",
        init_rng=octo_episode_rng_key(
            episode["policy_rng_seed"], episode["episode_id"]
        ),
        action_scale=1.0,
    )


def _load_policy(spec: Mapping[str, Any], episode: Mapping[str, Any]) -> dict[str, Any]:
    """Load the policy of one worker group; ``spec["checkpoint_hashes"]`` enables verification."""

    policy_id = str(episode["policy_id"])
    hashes = spec.get("checkpoint_hashes")
    if policy_id in RT1_POLICIES:
        checkpoint_root_value = spec.get("rt1_checkpoint_root")
        langembed_value = spec.get("langembed_model_path")
        tfhub_cache_value = spec.get("tfhub_cache_dir")
        if (
            not checkpoint_root_value
            or not langembed_value
            or not tfhub_cache_value
        ):
            raise RuntimeError(
                "RT-1 worker requires checkpoint root, language model, "
                "and TFHub cache"
            )
        checkpoint_id = str(episode["checkpoint_id"])
        checkpoint_path = (
            Path(str(checkpoint_root_value)) / checkpoint_id
        ).resolve(strict=True)
        langembed_path = Path(str(langembed_value))
        if not checkpoint_path.is_dir():
            raise FileNotFoundError(f"RT-1 checkpoint missing: {checkpoint_path}")
        if not langembed_path.exists():
            raise FileNotFoundError(
                f"local language embedding model missing: {langembed_path}"
            )
        tfhub_cache_path = Path(str(tfhub_cache_value)).resolve(strict=True)
        if hashes is not None:
            _verify_tree(
                "TFHub USE tree",
                sha256_artifact_tree(tfhub_cache_path, follow_symlinks=True),
                hashes["artifact_tree_hashes"].get("tfhub_use_langembed"),
            )
            _verify_tree(
                f"{checkpoint_id} checkpoint tree",
                sha256_checkpoint_tree(checkpoint_path),
                hashes["rt1_checkpoint_tree_hashes"].get(checkpoint_id),
            )
        _configure_tensorflow(int(spec["tf_memory_limit_mb"]))
        from simpler_env.policies.rt1.rt1_model import RT1Inference

        if hashes is not None:
            _verify_tree(
                f"{policy_id} controller source",
                _class_source_sha256(RT1Inference)[1],
                hashes["policy_hashes"].get(policy_id),
            )
        model = RT1Inference(
            saved_model_path=str(checkpoint_path),
            lang_embed_model_path=str(langembed_path),
            policy_setup="google_robot",
            action_scale=1.0,
        )
        return {"kind": "rt1", "model": model}

    if policy_id == OCTO_POLICY:
        snapshot_value = spec.get("octo_snapshot")
        if not snapshot_value:
            raise ContractError("Octo worker requires the octo-base snapshot path")
        snapshot_path = Path(str(snapshot_value)).resolve(strict=True)
        if not snapshot_path.is_dir():
            raise ContractError(f"Octo snapshot is not a directory: {snapshot_path}")
        if snapshot_path.name != PINNED_OCTO_HF_REVISION:
            raise ContractError(
                "Octo snapshot directory is not the pinned revision "
                f"{PINNED_OCTO_HF_REVISION}: {snapshot_path}"
            )
        if hashes is not None:
            _verify_tree(
                "Octo snapshot tree",
                sha256_artifact_tree(snapshot_path, follow_symlinks=True),
                hashes["artifact_tree_hashes"].get("octo_snapshot"),
            )
            t5_value = spec.get("t5_snapshot")
            if t5_value:
                _verify_tree(
                    "T5 tokenizer snapshot tree",
                    sha256_artifact_tree(
                        Path(str(t5_value)).resolve(strict=True), follow_symlinks=True
                    ),
                    hashes["artifact_tree_hashes"].get("t5_snapshot"),
                )
        _configure_tensorflow(int(spec["tf_memory_limit_mb"]))
        from simpler_env.policies.octo.octo_model import OctoInference
        from octo.model.octo_model import OctoModel

        if hashes is not None:
            _verify_tree(
                "Octo controller source",
                _class_source_sha256(OctoInference)[1],
                hashes["policy_hashes"].get(policy_id),
            )
        loaded_model = OctoModel.load_pretrained(str(snapshot_path))
        loader = _new_octo_inference(OctoInference, loaded_model, episode)
        return {
            "kind": "octo",
            "loaded_model": loader.model,
            "octo_class": OctoInference,
        }

    if policy_id == REFERENCE_POLICY:
        controller_value = spec.get("reference_controller")
        if not controller_value:
            raise RuntimeError("reference worker requires controller path")
        controller_path = Path(str(controller_value))
        if hashes is not None:
            _verify_tree(
                "scripted reference controller source",
                sha256_file(controller_path.resolve(strict=True)),
                hashes["policy_hashes"].get(policy_id),
            )
        controller_class = _load_reference_class(controller_path)
        return {"kind": "reference", "controller_class": controller_class}
    raise RuntimeError(f"unsupported policy: {policy_id}")


def _build_env(episode: Mapping[str, Any], policy_kind: str) -> Any:
    from simpler_env.utils.env.env_builder import (
        build_maniskill2_env,
        get_robot_control_mode,
    )

    policy_model = {
        "rt1": "rt1",
        "octo": "octo-base",
        "reference": "scripted_reference",
    }[policy_kind]
    control_mode = get_robot_control_mode(ROBOT_NAME, policy_model)
    orientation = str(episode["orientation"])
    if orientation not in {"lr_switch", "upright", "laid_vertically"}:
        raise RuntimeError(f"unsupported orientation: {orientation}")
    urdf_id = str(episode["urdf_id"])
    try:
        urdf_version = URDF_VERSION_BY_ID[urdf_id]
    except KeyError as exc:
        raise RuntimeError(f"unsupported URDF id: {urdf_id}") from exc
    additional = {
        orientation: True,
        "urdf_version": urdf_version,
        "prepackaged_config": False,
    }
    return build_maniskill2_env(
        ENV_NAME,
        obs_mode="rgbd",
        robot=ROBOT_NAME,
        sim_freq=int(episode["sim_freq"]),
        control_mode=control_mode,
        control_freq=int(episode["control_freq"]),
        max_episode_steps=int(episode["max_episode_steps"]),
        scene_name=SCENE_NAME,
        camera_cfgs={"add_segmentation": True},
        rgb_overlay_path=str(episode["_rgb_overlay_path"]),
        **additional,
    )


def _assert_episode_horizon(env: Any, horizon: int) -> None:
    """Fail as infrastructure unless Gymnasium TimeLimit owns the episode horizon."""

    env_spec = getattr(env, "spec", None)
    actual_horizon = getattr(env_spec, "max_episode_steps", None)
    if actual_horizon != horizon:
        raise InfraRefusal(
            "constructed environment spec.max_episode_steps does not match "
            f"the episode horizon: got {actual_horizon!r}, "
            f"expected {horizon}"
        )


def _episode_model(policy: Mapping[str, Any], episode: Mapping[str, Any]) -> Any:
    if policy["kind"] != "octo":
        return policy.get("model")
    # Reconstruct all mutable Octo state from the episode-derived key. The
    # heavyweight weights remain shared by every wrapper in this worker.
    return _new_octo_inference(
        policy["octo_class"], policy["loaded_model"], episode
    )


def _run_episode(
    env: Any,
    policy: Mapping[str, Any],
    episode: Mapping[str, Any],
) -> dict[str, Any]:
    import numpy as np

    from simpler_env.utils.env.observation_utils import (
        get_image_from_maniskill2_obs_dict,
    )

    reset_options = {
        "robot_init_options": {
            "init_xy": np.asarray(ROBOT_INIT_XY, dtype=np.float64),
            "init_rot_quat": np.asarray(
                ROBOT_INIT_QUAT_WXYZ, dtype=np.float64
            ),
        },
        "obj_init_options": {
            "init_xy": np.asarray(
                [
                    float(episode["requested_x_decimal"]),
                    float(episode["requested_y_decimal"]),
                ],
                dtype=np.float64,
            )
        },
    }
    obs, _ = env.reset(
        seed=int(episode["env_reset_seed"]),
        options=reset_options,
    )
    state_env = getattr(env, "unwrapped", env)
    is_final_subtask = env.is_final_subtask()
    task_description = env.get_language_instruction()
    policy_kind = str(policy["kind"])
    if policy_kind == "reference":
        controller = policy["controller_class"]()
        controller.reset(env)
        model = None
        image = None
    else:
        controller = None
        model = _episode_model(policy, episode)
        model.reset(task_description)
        image = get_image_from_maniskill2_obs_dict(env, obs)

    grasp_seen = False
    lift_seen = False
    # Mirror official maniskill2_evaluator.py:107,110,114-126: initialise to
    # failure, execute the action even when final-subtask termination is
    # predicted, and overwrite success with this step's done/terminated value.
    # ``terminated`` itself does not stop the official loop.
    success = False
    predicted_terminated = False
    truncated = False
    steps = 0
    # The registered Gymnasium TimeLimit is the sole authority on step horizon.
    # Its spec is checked immediately after construction in ``worker_main``.
    while not (predicted_terminated or truncated):
        if controller is not None:
            env_action = controller.act(env, obs)
        else:
            if model is None or image is None:
                raise RuntimeError("learned-policy episode lacks model/image state")
            _raw_action, action = model.step(image, task_description)
            predicted_terminated = bool(action["terminate_episode"][0] > 0)
            if predicted_terminated and not is_final_subtask:
                predicted_terminated = False
                env.advance_to_next_subtask()
            env_action = np.concatenate(
                [action["world_vector"], action["rot_axangle"], action["gripper"]]
            )

        obs, _reward, terminated, truncated, info = env.step(env_action)
        steps += 1
        success = bool(terminated)
        stats = info.get("episode_stats", getattr(state_env, "episode_stats", {}))
        grasp_seen = grasp_seen or bool(
            stats.get("grasped", info.get("is_grasped", False))
        )
        lift_seen = lift_seen or bool(
            int(stats.get("n_lift_significant", 0)) > 0
            or getattr(state_env, "lifted_obj", False)
        )
        if controller is None:
            new_description = env.get_language_instruction()
            if new_description != task_description:
                task_description = new_description
            image = get_image_from_maniskill2_obs_dict(env, obs)
        is_final_subtask = env.is_final_subtask()
    if steps < 1:
        raise RuntimeError("episode executed zero environment steps")
    return {
        "grasp": bool(grasp_seen),
        "lift": bool(lift_seen),
        "success": bool(success),
        "steps": steps,
    }


def _append_episode_result(
    *,
    spec: Mapping[str, Any],
    episode: Mapping[str, Any],
    wall_time_seconds: float,
    outcome: Mapping[str, Any],
) -> None:
    record: dict[str, Any] = {
        **dict(episode),
        **dict(outcome),
        "wall_time_seconds": float(wall_time_seconds),
    }
    path = Path(str(spec["results_jsonl"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def worker_main(args: argparse.Namespace) -> int:
    spec = load_json_strict(args.worker_spec)
    if not isinstance(spec, dict):
        raise ContractError("worker spec root must be an object")
    episodes = spec.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ContractError("worker spec has no episodes")
    first = episodes[0]
    expected_group = _group_key(first)
    if any(_group_key(episode) != expected_group for episode in episodes):
        raise ContractError("worker spec crosses environment groups")

    os.chdir(str(spec["simplerenv_dir"]))
    try:
        policy = _load_policy(spec, first)
        env_episode = dict(first)
        env_episode["_rgb_overlay_path"] = spec["rgb_overlay_path"]
        env = _build_env(env_episode, str(policy["kind"]))
        _assert_episode_horizon(env, int(first["max_episode_steps"]))
    except BaseException:
        traceback.print_exc()
        return EXIT_WORKER_FAILED

    try:
        for episode in episodes:
            start = time.monotonic()
            try:
                outcome = _run_episode(env, policy, episode)
            except BaseException:
                traceback.print_exc()
                return EXIT_WORKER_FAILED
            _append_episode_result(
                spec=spec,
                episode=episode,
                wall_time_seconds=time.monotonic() - start,
                outcome=outcome,
            )
            print(
                f"EPISODE {episode['episode_id'][:12]} policy={episode['policy_id']} "
                f"cell={episode['canonical_cell_id']} point={episode['base_point_id']} "
                f"success={int(outcome['success'])} steps={outcome['steps']}",
                flush=True,
            )
    finally:
        env.close()
    return 0


def _read_existing_results(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            records[str(record["episode_id"])] = record
    return records


def _select_episodes(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = load_episode_list(args.episodes)
    selected = episodes_for_stage(manifest["episodes"], args.stage)
    start = 0 if args.start is None else args.start
    end = len(selected) if args.end is None else args.end
    if start < 0 or end > len(selected) or end <= start:
        raise ContractError(
            f"slice [{start},{end}) is not a non-empty range within the "
            f"{len(selected)} selected episodes"
        )
    return manifest, selected[start:end]


def _dry_run(selected: list[dict[str, Any]]) -> int:
    groups = contiguous_groups(selected)
    print(
        f"{'index':>5s} {'endpoint':16s} {'policy':16s} {'seed':>4s} {'orientation':15s} "
        f"{'urdf':18s} {'cell':16s} {'point':6s} {'x':>10s} {'y':>8s} {'sim_freq':>8s}"
    )
    index = 0
    for group in groups:
        for episode in group:
            print(
                f"{index:5d} {episode['endpoint']:16s} {episode['policy_id']:16s} "
                f"{episode['policy_rng_seed']:4d} {episode['orientation']:15s} "
                f"{episode['urdf_id']:18s} {episode['canonical_cell_id']:16s} "
                f"{episode['base_point_id']:6s} {episode['requested_x_decimal']:>10s} "
                f"{episode['requested_y_decimal']:>8s} {episode['sim_freq']:8d}"
            )
            index += 1
    print(f"DRY_RUN episodes={len(selected)} worker_groups={len(groups)}")
    return 0


def run_stage(args: argparse.Namespace) -> int:
    manifest, selected = _select_episodes(args)
    if args.dry_run:
        return _dry_run(selected)
    for name in ("simplerenv_dir", "output_dir"):
        if getattr(args, name) is None:
            raise ContractError(f"--{name.replace('_', '-')} is required")
    policies = {str(episode["policy_id"]) for episode in selected}
    if policies & RT1_POLICIES and (
        args.rt1_checkpoint_root is None
        or args.langembed_model_path is None
        or args.tfhub_cache_dir is None
    ):
        raise ContractError(
            "RT-1 episodes require --rt1-checkpoint-root, --langembed-model-path "
            "and --tfhub-cache-dir"
        )
    if OCTO_POLICY in policies and args.octo_snapshot is None:
        raise ContractError("Octo episodes require --octo-snapshot")
    checkpoint_hashes = None
    if args.verify_checkpoints:
        checkpoint_hashes = load_json_strict(args.checkpoint_hashes)
        if not isinstance(checkpoint_hashes, dict):
            raise ContractError("checkpoint hashes file root must be an object")
    rgb_overlay_path = (
        args.simplerenv_dir / DEFAULT_RGB_OVERLAY
        if args.rgb_overlay_path is None
        else args.rgb_overlay_path
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = args.output_dir / "results.jsonl"
    existing = _read_existing_results(results_jsonl)
    groups = contiguous_groups(selected)
    print(
        f"RUN_BEGIN stage={args.stage} episodes={len(selected)} "
        f"already_done={sum(episode['episode_id'] in existing for episode in selected)} "
        f"groups={len(groups)}",
        flush=True,
    )
    for group_index, group in enumerate(groups):
        pending = [episode for episode in group if episode["episode_id"] not in existing]
        if not pending:
            continue
        worker_dir = args.output_dir / "workers" / f"{args.stage}_{group_index:04d}"
        worker_dir.mkdir(parents=True, exist_ok=True)
        spec_path = worker_dir / "spec.json"
        spec = {
            "episodes": pending,
            "results_jsonl": str(results_jsonl.resolve()),
            "simplerenv_dir": str(args.simplerenv_dir.resolve()),
            "rt1_checkpoint_root": (
                None if args.rt1_checkpoint_root is None
                else str(args.rt1_checkpoint_root.resolve())
            ),
            "langembed_model_path": (
                None if args.langembed_model_path is None
                else str(args.langembed_model_path.resolve())
            ),
            "tfhub_cache_dir": (
                None if args.tfhub_cache_dir is None
                else str(args.tfhub_cache_dir.resolve())
            ),
            "octo_snapshot": (
                None if args.octo_snapshot is None else str(args.octo_snapshot.resolve())
            ),
            "t5_snapshot": (
                None if args.t5_snapshot is None else str(args.t5_snapshot.resolve())
            ),
            "reference_controller": str(args.reference_controller.resolve()),
            "rgb_overlay_path": str(rgb_overlay_path.resolve()),
            "tf_memory_limit_mb": args.tf_memory_limit_mb,
            "checkpoint_hashes": checkpoint_hashes,
        }
        atomic_write_json(spec_path, spec)
        first = pending[0]
        print(
            f"WORKER_BEGIN group={group_index + 1}/{len(groups)} "
            f"policy={first['policy_id']} seed={first['policy_rng_seed']} "
            f"orientation={first['orientation']} urdf={first['urdf_id']} "
            f"sim_freq={first['sim_freq']} pending={len(pending)}",
            flush=True,
        )
        with (worker_dir / "worker.log").open("ab") as log:
            completed = subprocess.run(
                [sys.executable, "-u", str(Path(__file__).resolve()), "--worker-spec", str(spec_path)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        existing = _read_existing_results(results_jsonl)
        still_pending = [
            episode for episode in group if episode["episode_id"] not in existing
        ]
        if completed.returncode != 0 or still_pending:
            print(
                f"WORKER_FAILED group={group_index + 1}/{len(groups)} "
                f"rc={completed.returncode} pending={len(still_pending)} "
                f"log={worker_dir / 'worker.log'}",
                flush=True,
            )
            return EXIT_WORKER_FAILED
        print(
            f"WORKER_DONE group={group_index + 1}/{len(groups)} "
            f"completed={sum(episode['episode_id'] in existing for episode in selected)}/{len(selected)}",
            flush=True,
        )

    ordered = [existing[episode["episode_id"]] for episode in manifest["episodes"] if episode["episode_id"] in existing]
    atomic_write_json(args.output_dir / "results.json", {"results": ordered})
    print(
        f"RUN_COMPLETE stage={args.stage} episodes={len(selected)} "
        f"results={args.output_dir / 'results.json'}",
        flush=True,
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--worker-spec", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--episodes", type=Path, default=EPISODE_LIST_PATH,
                        help="episode list (.json or .json.gz)")
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all",
                        help="which episodes to run")
    parser.add_argument("--start", type=int, help="first index within the selected stage")
    parser.add_argument("--end", type=int, help="end index (exclusive) within the selected stage")
    parser.add_argument("--dry-run", action="store_true",
                        help="list the selected episodes and worker groups, then exit")
    parser.add_argument("--output-dir", type=Path, help="receives results.jsonl, results.json and worker logs")
    parser.add_argument("--simplerenv-dir", type=Path,
                        help="SimplerEnv checkout (with ManiSkill2_real2sim); the worker runs from it")
    parser.add_argument("--rt1-checkpoint-root", type=Path,
                        help="directory holding the four RT-1 SavedModel directories")
    parser.add_argument("--langembed-model-path", type=Path,
                        help="Universal Sentence Encoder model directory for RT-1")
    parser.add_argument("--tfhub-cache-dir", type=Path, help="TFHub cache directory for RT-1")
    parser.add_argument("--octo-snapshot", type=Path,
                        help="rail-berkeley/octo-base snapshot directory at the pinned revision")
    parser.add_argument("--t5-snapshot", type=Path,
                        help="t5-base tokenizer snapshot directory (verified only with --verify-checkpoints)")
    parser.add_argument("--reference-controller", type=Path, default=DEFAULT_REFERENCE_CONTROLLER)
    parser.add_argument("--rgb-overlay-path", type=Path,
                        help="real-image overlay; default is SimplerEnv's google_coke_can_real_eval_1.png")
    parser.add_argument("--tf-memory-limit-mb", type=int, default=3072)
    parser.add_argument("--verify-checkpoints", action="store_true",
                        help="check checkpoint, snapshot and controller SHA256 against --checkpoint-hashes")
    parser.add_argument("--checkpoint-hashes", type=Path, default=DEFAULT_CHECKPOINT_HASHES)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.worker_spec is not None:
            return worker_main(args)
        return run_stage(args)
    except InfraRefusal as exc:
        print(f"INFRA_ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_WORKER_FAILED
    except (ContractError, OSError, ValueError) as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
