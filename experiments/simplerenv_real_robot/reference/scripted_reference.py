"""Privileged scripted reference for the standing SimplerEnv coke can.

The controller intentionally consumes simulator state rather than ``obs``.  Its
output matches the frozen Google-Robot control mode exactly:

    [delta_position_in_robot_base_xyz (3),
     delta_rotation_rotvec_in_robot_base_xyz (3),
     normalized_target_delta_gripper (1)]

Source contract (SimplerEnv 06accac / ManiSkill2_real2sim ef7a4d4):

* ``agents/configs/google_robot/defaults.py:168-200,241-307`` configures the
  non-normalized 6-D ``ee_align`` arm controller and normalized target-delta
  gripper controller.
* ``agents/controllers/pd_ee_pose.py:192-205`` interprets the last three arm
  values as a SciPy rotation vector and applies both deltas in the robot-base
  axes (with the translation origin at the current EE).
* ``agents/robots/googlerobot.py:158-171`` constructs a pose directly from the
  supplied axes and center (there is no frame conversion), with local gripper z
  as approach and local y as closing.
* ``simpler_env/evaluation/maniskill2_evaluator.py:121-124`` concatenates arm
  translation, arm rotation vector, and gripper in that order.

This is a bounded feasibility probe, not a general manipulation planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Any, Optional

import numpy as np
from scipy.spatial.transform import Rotation


CONTROL_MODE = (
    "arm_pd_ee_delta_pose_align_interpolate_by_planner_"
    "gripper_pd_joint_target_delta_pos_interpolate_by_planner"
)


class Phase(str, Enum):
    PRE_GRASP = "pre_grasp"
    ALIGN = "align"
    DESCEND = "descend"
    GRASP = "grasp"
    LIFT = "lift"
    FAILED = "failed"


@dataclass(frozen=True)
class ReferenceConfig:
    """Geometry and control constants of the scripted reference.

    Each value has a one-line physical justification.
    """

    # Ten centimetres above the asset bbox clears a roughly 12.2 cm-tall can
    # before orientation alignment and descent.
    approach_clearance_m: float = 0.10

    # Pinch 20% of a half-height above COM: upper-middle sidewall contact while
    # retaining several centimetres of table clearance for the fingertips.
    grasp_height_fraction_of_half_height: float = 0.20

    # Twelve centimetres is 6x the env's significant-lift threshold (0.02 m).
    lift_height_m: float = 0.12

    # Keep the IK goal 20 cm ahead of the measured TCP.  This is deliberately
    # larger than one 3 Hz planner interval, so repeated replanning continues
    # toward the waypoint instead of starving on measured-relative 5 cm goals.
    max_translation_step_m: float = 0.20

    # The complete ~15 cm descent is handed to the joint trajectory planner;
    # its configured velocity/acceleration limits, rather than Cartesian
    # command clipping, determine the executed cadence.
    max_descend_step_m: float = 0.18

    # Hold corrections remain bounded after contact is possible.
    max_hold_step_m: float = 0.05

    # A 0.60 rad goal stays within the native rotation action bounds while
    # remaining well ahead of one planner interval if a correction is needed.
    max_rotation_step_rad: float = 0.60

    # Two centimetres is sufficient to begin the independent ALIGN phase while
    # allowing for low-frequency Cartesian tracking error.
    pregrasp_position_tolerance_m: float = 0.020

    # Two centimetres clears the largest observed near-cell miss (1.27 cm)
    # while keeping the TCP center inside the roughly 6.6 cm can diameter.
    waypoint_position_tolerance_m: float = 0.020

    # 0.22 rad (~12.6 degrees) clears the largest observed near-cell full-SO(3)
    # miss (0.156 rad) without changing the proven natural grasp orientation.
    orientation_tolerance_rad: float = 0.22

    # Treat an IK endpoint as planner-conditioned only when every finite arm
    # joint retains at least 10% of its range on both sides.  Head joints are
    # excluded because they are in the controller mask but not the TCP chain.
    minimum_joint_limit_margin_fraction: float = 0.10

    # Two consecutive in-tolerance observations constitute a deterministic
    # settle check for ALIGN and DESCEND.
    settle_steps: int = 2

    # The environment itself defines a confirmed consecutive grasp as >=5.
    grasp_confirm_steps: int = 5

    # Source gripper convention: +1 advances the normalized target-delta joint
    # command toward its positive (closed) limit; -1 advances toward open.
    gripper_open: float = -1.0
    gripper_close: float = 1.0

    # Used only if the installed asset database unexpectedly lacks a bbox.
    # 0.061 m is half the nominal 0.122 m height of a standard 12 oz can.
    fallback_can_half_height_m: float = 0.061

    # Used only with the bbox fallback; 0.033 m is the nominal can radius.
    fallback_can_radius_m: float = 0.033


class ScriptedCokeCanReference:
    """Deterministic privileged finite-state waypoint controller.

    The phase budgets sum to 80, the official episode horizon.  A timed-out
    phase transitions to FAILED and emits a stationary command, so an episode
    cannot hang or silently skip a failed waypoint.
    """

    PHASE_BUDGETS = {
        # Successful shifted runs completed all five phases in 25--27 steps in
        # 2054715.  Reassign eight PRE_GRASP and two DESCEND steps to the
        # close-but-starved ALIGN phase; the post-ALIGN phases still retain 40.
        Phase.PRE_GRASP: 22,
        Phase.ALIGN: 18,
        Phase.DESCEND: 16,
        Phase.GRASP: 14,
        Phase.LIFT: 10,
    }

    # Keep reset-time conditioning probes identical to the online safety
    # backoff used for every emitted arm command.
    IK_BACKOFF_SCALES = (1.0, 0.5, 0.25, 0.125)

    def __init__(self, config: Optional[ReferenceConfig] = None) -> None:
        self.config = config or ReferenceConfig()
        self._env: Optional[Any] = None
        self.phase = Phase.FAILED
        self.phase_steps = 0
        self.total_steps = 0
        self.failure_reason: Optional[str] = "not_reset"
        self._settled_steps = 0
        self._target_rotation_world: Optional[Rotation] = None
        self._lift_target_world: Optional[np.ndarray] = None
        self.object_half_height_m = self.config.fallback_can_half_height_m
        self.object_top_offset_from_com_m = self.config.fallback_can_half_height_m
        self.bbox_source = "fallback_not_reset"
        self.initial_bbox_world_corners = np.empty((0, 3), dtype=np.float64)
        self._grasp_confirmed = False
        self.orientation_strategy = "not_reset"
        self._ik_diagnostics: dict[str, Any] = {}
        self._online_ik_attempts = 0
        self._online_ik_rejections = 0
        self._online_ik_all_failed = 0
        self._min_accepted_ik_scale: Optional[float] = None
        self._last_online_ik_error: Optional[str] = None
        self._tracking: dict[str, dict[str, Optional[float]]] = {}

    @staticmethod
    def _unwrap(env: Any) -> Any:
        return getattr(env, "unwrapped", env)

    @staticmethod
    def _rotation_from_wxyz(q: Any) -> Rotation:
        q_wxyz = np.asarray(q, dtype=np.float64)
        if q_wxyz.shape != (4,):
            raise ValueError(f"Expected a wxyz quaternion, got {q_wxyz.shape}")
        return Rotation.from_quat(q_wxyz[[1, 2, 3, 0]])

    @staticmethod
    def _clip_norm(vector: np.ndarray, max_norm: float) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if norm <= max_norm or norm < 1e-12:
            return vector
        return vector * (max_norm / norm)

    @staticmethod
    def _unit_vector(vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if vector.shape != (3,) or not np.isfinite(norm) or norm < 1e-12:
            raise ValueError(f"Expected a finite nonzero 3-vector, got {vector}")
        return vector / norm

    @classmethod
    def _angle_between_rad(cls, first: np.ndarray, second: np.ndarray) -> float:
        first_unit = cls._unit_vector(first)
        second_unit = cls._unit_vector(second)
        cosine = float(np.clip(np.dot(first_unit, second_unit), -1.0, 1.0))
        return float(np.arccos(cosine))

    def _read_asset_bbox(self, state_env: Any) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return world bbox corners, scaled local sizes, and exact-bbox flag."""

        model_info = state_env.model_db.get(state_env.model_id, {})
        bbox = model_info.get("bbox")
        if bbox is not None:
            bbox_min = np.asarray(bbox.get("min"), dtype=np.float64)
            bbox_max = np.asarray(bbox.get("max"), dtype=np.float64)
            scale = float(state_env.model_scale)
            if (
                bbox_min.shape == (3,)
                and bbox_max.shape == (3,)
                and np.all(np.isfinite(bbox_min))
                and np.all(np.isfinite(bbox_max))
                and np.all(bbox_max > bbox_min)
                and np.isfinite(scale)
                and scale > 0
            ):
                local_corners = np.asarray(
                    list(
                        product(
                            (bbox_min[0], bbox_max[0]),
                            (bbox_min[1], bbox_max[1]),
                            (bbox_min[2], bbox_max[2]),
                        )
                    ),
                    dtype=np.float64,
                )
                actor_pose = state_env.obj.pose
                actor_rotation = self._rotation_from_wxyz(actor_pose.q)
                world_corners = actor_rotation.apply(local_corners * scale)
                world_corners += np.asarray(actor_pose.p, dtype=np.float64)
                return world_corners, (bbox_max - bbox_min) * scale, True

        # A source checkout without the asset database lacks the bbox.  This
        # fallback is reported in the diagnostics; the installed asset bbox
        # is the intended path.
        center = np.asarray(state_env.obj_pose.p, dtype=np.float64)
        r = self.config.fallback_can_radius_m
        h = self.config.fallback_can_half_height_m
        world_corners = np.asarray(
            list(
                product(
                    (center[0] - r, center[0] + r),
                    (center[1] - r, center[1] + r),
                    (center[2] - h, center[2] + h),
                )
            ),
            dtype=np.float64,
        )
        return world_corners, np.array([2 * r, 2 * r, 2 * h]), False

    def _choose_closing_axis_world(
        self, state_env: Any, local_bbox_size: np.ndarray, exact_bbox: bool
    ) -> np.ndarray:
        """Choose a horizontal can radial axis nearest robot-base +y."""

        base_rotation = self._rotation_from_wxyz(state_env.agent.robot.pose.q)
        base_y_world = base_rotation.apply(np.array([0.0, 1.0, 0.0]))
        base_y_world[2] = 0.0
        base_y_world /= max(float(np.linalg.norm(base_y_world)), 1e-12)

        if not exact_bbox:
            return base_y_world

        # The longest bbox axis is the cylinder axis.  Pick one of the two
        # radial axes, projected to the tabletop, that minimizes wrist yaw from
        # robot-base +y.  The standing can is radially symmetric.
        actor_rotation = self._rotation_from_wxyz(state_env.obj.pose.q)
        long_axis = int(np.argmax(local_bbox_size))
        candidates: list[tuple[float, np.ndarray]] = []
        for axis_index in range(3):
            if axis_index == long_axis:
                continue
            local_axis = np.zeros(3, dtype=np.float64)
            local_axis[axis_index] = 1.0
            world_axis = actor_rotation.apply(local_axis)
            world_axis[2] = 0.0
            axis_norm = float(np.linalg.norm(world_axis))
            if axis_norm < 1e-8:
                continue
            world_axis /= axis_norm
            score = abs(float(np.dot(world_axis, base_y_world)))
            candidates.append((score, world_axis))

        if not candidates:
            return base_y_world
        closing = max(candidates, key=lambda item: item[0])[1]
        if float(np.dot(closing, base_y_world)) < 0:
            closing = -closing
        return closing

    def _arm_controller(self) -> Any:
        """Return the exposed Cartesian arm controller or fail closed."""

        assert self._env is not None
        combined = self._env.agent.controller
        controllers = getattr(combined, "controllers", None)
        arm = controllers.get("arm") if controllers is not None else None
        if arm is None or not callable(getattr(arm, "compute_ik", None)):
            raise AttributeError(
                "Expected agent.controller.controllers['arm'].compute_ik"
            )
        if not callable(getattr(arm, "compute_target_pose", None)):
            raise AttributeError(
                "Expected agent.controller.controllers['arm'].compute_target_pose"
            )
        return arm

    def _build_world_pose(
        self, position_world: np.ndarray, rotation_world: Rotation
    ) -> Any:
        """Build a SAPIEN pose in world coordinates from world-frame inputs."""

        assert self._env is not None
        approach_world = rotation_world.apply(np.array([0.0, 0.0, 1.0]))
        closing_world = rotation_world.apply(np.array([0.0, 1.0, 0.0]))
        # googlerobot.build_grasp_pose copies these axes and center directly into
        # a transform, so world inputs produce a world pose.
        return self._env.agent.build_grasp_pose(
            approach_world,
            closing_world,
            np.asarray(position_world, dtype=np.float64),
        )

    @staticmethod
    def _joint_limit_margin_report(arm: Any, solution: np.ndarray) -> dict[str, Any]:
        """Measure normalized clearance to finite TCP-chain joint limits."""

        joint_limits = np.asarray(arm.articulation.get_qlimits(), dtype=np.float64)[
            arm.joint_indices
        ]
        expected_shape = (len(arm.joint_indices), 2)
        if joint_limits.shape != expected_shape:
            raise ValueError(
                f"invalid_joint_limits_shape={joint_limits.shape},"
                f"expected={expected_shape}"
            )
        joint_names = [
            str(getattr(joint, "name", f"joint_{index}"))
            for index, joint in enumerate(arm.joints)
        ]
        lower = joint_limits[:, 0]
        upper = joint_limits[:, 1]
        widths = upper - lower
        eligible = np.asarray(
            [not name.startswith("joint_head") for name in joint_names], dtype=bool
        )
        eligible &= np.isfinite(lower) & np.isfinite(upper) & (widths > 1e-9)
        if not np.any(eligible):
            raise ValueError("no_finite_tcp_chain_joint_limits")

        lower_fraction = (solution[eligible] - lower[eligible]) / widths[eligible]
        upper_fraction = (upper[eligible] - solution[eligible]) / widths[eligible]
        margins = np.minimum(lower_fraction, upper_fraction)
        eligible_indices = np.flatnonzero(eligible)
        limiting_local_index = int(np.argmin(margins))
        limiting_joint_index = int(eligible_indices[limiting_local_index])
        margin = float(margins[limiting_local_index])
        return {
            "fraction": margin,
            "limiting_joint": joint_names[limiting_joint_index],
            "within_limits": bool(margin >= -1e-9),
        }

    def _probe_world_pose_reachability(self, pose_world: Any) -> dict[str, Any]:
        """Probe endpoint IK and joint-limit conditioning in the control frame."""

        assert self._env is not None
        try:
            arm = self._arm_controller()
            pose_base = self._env.agent.robot.pose.inv().transform(pose_world)
            solution = arm.compute_ik(pose_base)
            if solution is None:
                return {
                    "ik": "infeasible",
                    "error": None,
                    "joint_limit_margin_fraction": None,
                    "joint_limit_margin_joint": None,
                    "within_joint_limits": False,
                }
            solution = np.asarray(solution, dtype=np.float64)
            expected_shape = (len(arm.joint_indices),)
            if solution.shape != expected_shape or not np.all(np.isfinite(solution)):
                return {
                    "ik": "error",
                    "error": (
                        f"invalid_solution_shape={solution.shape},expected={expected_shape}"
                    ),
                    "joint_limit_margin_fraction": None,
                    "joint_limit_margin_joint": None,
                    "within_joint_limits": False,
                }
            margin = self._joint_limit_margin_report(arm, solution)
            return {
                "ik": "ok",
                "error": None,
                "joint_limit_margin_fraction": margin["fraction"],
                "joint_limit_margin_joint": margin["limiting_joint"],
                "within_joint_limits": margin["within_limits"],
            }
        except Exception as exc:  # preserve a self-diagnosing run
            return {
                "ik": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "joint_limit_margin_fraction": None,
                "joint_limit_margin_joint": None,
                "within_joint_limits": False,
            }

    def _probe_world_pose_ik(self, pose_world: Any) -> tuple[str, Optional[str]]:
        """Compatibility view of the richer endpoint reachability probe."""

        report = self._probe_world_pose_reachability(pose_world)
        return str(report["ik"]), report["error"]

    def _probe_arm_delta_ik(self, arm_delta: np.ndarray) -> tuple[str, Optional[str]]:
        """Probe one exact measured-relative native arm command without counters."""

        try:
            arm = self._arm_controller()
            target_pose_base = arm.compute_target_pose(
                arm.ee_pose_at_base, np.asarray(arm_delta, dtype=np.float64)
            )
            solution = arm.compute_ik(target_pose_base)
            if solution is None:
                return "infeasible", None
            solution = np.asarray(solution, dtype=np.float64)
            expected_shape = (len(arm.joint_indices),)
            if solution.shape != expected_shape or not np.all(np.isfinite(solution)):
                return (
                    "error",
                    f"invalid_solution_shape={solution.shape},expected={expected_shape}",
                )
            return "ok", None
        except Exception as exc:
            return "error", f"{type(exc).__name__}: {exc}"

    def _desired_arm_delta(
        self,
        target_position_world: np.ndarray,
        target_rotation_world: Optional[Rotation],
        translation_cap_m: float,
    ) -> np.ndarray:
        """Build the exact unclipped-by-backoff six-dimensional arm command."""

        assert self._env is not None
        tcp_pose = self._env.tcp.pose
        tcp_position_world = np.asarray(tcp_pose.p, dtype=np.float64)
        base_world = self._rotation_from_wxyz(self._env.agent.robot.pose.q)

        # ee_align translation uses robot-base axes even though policy wrappers
        # call this field ``world_vector``.
        delta_position_world = self._clip_norm(
            np.asarray(target_position_world) - tcp_position_world,
            translation_cap_m,
        )
        delta_position_base = base_world.inv().apply(delta_position_world)

        if target_rotation_world is None:
            delta_rotvec_base = np.zeros(3, dtype=np.float64)
        else:
            current_world = self._rotation_from_wxyz(tcp_pose.q)
            current_base = base_world.inv() * current_world
            target_base = base_world.inv() * target_rotation_world
            # pd_ee_pose.py premultiplies: R_target = R_delta @ R_current.
            delta_base = target_base * current_base.inv()
            delta_rotvec_base = self._clip_norm(
                delta_base.as_rotvec(), self.config.max_rotation_step_rad
            )

        return np.concatenate([delta_position_base, delta_rotvec_base]).astype(
            np.float64
        )

    def _probe_reset_seed_step_scale(
        self,
        target_position_world: np.ndarray,
        target_rotation_world: Rotation,
        translation_cap_m: float,
    ) -> dict[str, Any]:
        """Predict online backoff from reset for one candidate waypoint.

        The articulation cannot be advanced during reset-time selection, so
        every probe honestly uses the episode-reset TCP and IK seed.  Applying
        the same command construction and scale ladder as :meth:`_make_action`
        still discriminates candidates that are merely endpoint-feasible from
        candidates whose first measured-relative IK step is well conditioned.
        """

        desired_arm_delta = self._desired_arm_delta(
            target_position_world,
            target_rotation_world,
            translation_cap_m,
        )
        last_error: Optional[str] = None
        for rejected_scales, scale in enumerate(self.IK_BACKOFF_SCALES):
            status, error = self._probe_arm_delta_ik(desired_arm_delta * scale)
            if error is not None:
                last_error = error
            if status == "ok":
                return {
                    "accepted_scale": float(scale),
                    "predicted_rejections": int(rejected_scales),
                    "last_error": last_error,
                }
        return {
            "accepted_scale": None,
            "predicted_rejections": len(self.IK_BACKOFF_SCALES),
            "last_error": last_error,
        }

    def _reset_tracking(self) -> None:
        self._tracking = {
            phase.value: {
                "start_pos_err_m": None,
                "min_pos_err_m": None,
                "start_rot_err_rad": None,
                "min_rot_err_rad": None,
                "start_approach_axis_err_deg": None,
                "min_approach_axis_err_deg": None,
                "approach_axis_err_deg": None,
            }
            for phase in (
                Phase.PRE_GRASP,
                Phase.ALIGN,
                Phase.DESCEND,
                Phase.GRASP,
                Phase.LIFT,
            )
        }

    def _tracking_target_world(self) -> Optional[np.ndarray]:
        if self.phase in (Phase.PRE_GRASP, Phase.ALIGN):
            return self._pregrasp_target_world()
        if self.phase in (Phase.DESCEND, Phase.GRASP):
            return self._grasp_target_world()
        if self.phase == Phase.LIFT:
            return self._lift_target_world
        return None

    def _record_tracking(self) -> None:
        """Record phase-entry and best observed Cartesian tracking errors."""

        if self._env is None or self.phase == Phase.FAILED:
            return
        target_world = self._tracking_target_world()
        if target_world is None:
            return
        entry = self._tracking[self.phase.value]
        pos_err = self._position_error_m(target_world)
        rot_err = self._orientation_error_rad()
        approach_axis_err_deg = float(np.rad2deg(self._approach_axis_error_rad()))
        if entry["start_pos_err_m"] is None:
            entry["start_pos_err_m"] = pos_err
            entry["start_rot_err_rad"] = rot_err
            entry["start_approach_axis_err_deg"] = approach_axis_err_deg
        current_min_pos = entry["min_pos_err_m"]
        current_min_rot = entry["min_rot_err_rad"]
        current_min_approach = entry["min_approach_axis_err_deg"]
        entry["min_pos_err_m"] = (
            pos_err if current_min_pos is None else min(current_min_pos, pos_err)
        )
        entry["min_rot_err_rad"] = (
            rot_err if current_min_rot is None else min(current_min_rot, rot_err)
        )
        entry["min_approach_axis_err_deg"] = (
            approach_axis_err_deg
            if current_min_approach is None
            else min(current_min_approach, approach_axis_err_deg)
        )
        entry["approach_axis_err_deg"] = approach_axis_err_deg

    def reset(self, env: Any) -> None:
        """Reset the FSM from privileged simulator state."""

        state_env = self._unwrap(env)
        for attribute in ("obj", "obj_pose", "tcp", "agent", "model_db"):
            if not hasattr(state_env, attribute):
                raise AttributeError(
                    f"Environment lacks privileged attribute {attribute!r}"
                )
        if state_env.agent.control_mode != CONTROL_MODE:
            raise ValueError(
                f"Expected control mode {CONTROL_MODE!r}, got "
                f"{state_env.agent.control_mode!r}"
            )

        mapping = getattr(state_env.agent.controller, "action_mapping", {})
        if mapping.get("arm") != (0, 6) or mapping.get("gripper") != (6, 7):
            raise ValueError(f"Unexpected flattened action mapping: {mapping}")

        corners, local_bbox_size, exact_bbox = self._read_asset_bbox(state_env)
        obj_com_z = float(state_env.obj_pose.p[2])
        bbox_bottom_z = float(np.min(corners[:, 2]))
        bbox_top_z = float(np.max(corners[:, 2]))
        half_height = 0.5 * (bbox_top_z - bbox_bottom_z)
        top_offset = bbox_top_z - obj_com_z
        if not (0.02 <= half_height <= 0.15 and 0.01 <= top_offset <= 0.20):
            raise ValueError(
                "Implausible installed can bbox relative to COM: "
                f"half_height={half_height:.6f}, top_offset={top_offset:.6f}"
            )

        self._env = state_env
        self.phase = Phase.PRE_GRASP
        self.phase_steps = 0
        self.total_steps = 0
        self.failure_reason = None
        self._settled_steps = 0
        self._lift_target_world = None
        self.object_half_height_m = half_height
        self.object_top_offset_from_com_m = top_offset
        self.bbox_source = "installed_asset_db" if exact_bbox else "nominal_can_fallback"
        self.initial_bbox_world_corners = corners.copy()
        self._grasp_confirmed = False
        self.orientation_strategy = "reset_tcp_world"
        reset_rotation_world = self._rotation_from_wxyz(state_env.tcp.pose.q)
        self._target_rotation_world = reset_rotation_world
        self._online_ik_attempts = 0
        self._online_ik_rejections = 0
        self._online_ik_all_failed = 0
        self._min_accepted_ik_scale = None
        self._last_online_ik_error = None
        self._reset_tracking()

        # Preserve the natural reset-TCP orientation.  Bounded local-z yaw
        # variants change only the closing direction, not the natural approach
        # axis.  Rank them with the proven v3 endpoint/path IK and exact online
        # backoff probes; no approach direction is forced.
        orientation_candidates = [
            ("reset_tcp_world", reset_rotation_world),
            (
                "reset_tcp_world_local_z_yaw_p45",
                reset_rotation_world
                * Rotation.from_rotvec(np.array([0.0, 0.0, np.pi / 4])),
            ),
            (
                "reset_tcp_world_local_z_yaw_m45",
                reset_rotation_world
                * Rotation.from_rotvec(np.array([0.0, 0.0, -np.pi / 4])),
            ),
            (
                "reset_tcp_world_local_z_yaw_p90",
                reset_rotation_world
                * Rotation.from_rotvec(np.array([0.0, 0.0, np.pi / 2])),
            ),
            (
                "reset_tcp_world_local_z_yaw_m90",
                reset_rotation_world
                * Rotation.from_rotvec(np.array([0.0, 0.0, -np.pi / 2])),
            ),
        ]
        pregrasp_target_world = self._pregrasp_target_world()
        grasp_target_world = self._grasp_target_world()
        descend_midpoint_target_world = 0.5 * (
            pregrasp_target_world + grasp_target_world
        )
        waypoint_specs = (
            (
                "pregrasp",
                pregrasp_target_world,
                self.config.max_hold_step_m,
            ),
            (
                "descend_midpoint",
                descend_midpoint_target_world,
                self.config.max_descend_step_m,
            ),
            (
                "grasp",
                grasp_target_world,
                self.config.max_descend_step_m,
            ),
        )
        candidate_reports: list[dict[str, Any]] = []
        world_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        local_approach = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        for strategy, candidate_rotation in orientation_candidates:
            approach_axis_world = self._unit_vector(
                candidate_rotation.apply(local_approach)
            )
            approach_tilt_rad = self._angle_between_rad(approach_axis_world, world_down)
            waypoint_ik: dict[str, str] = {}
            waypoint_errors: dict[str, Optional[str]] = {}
            waypoint_reachability: dict[str, dict[str, Any]] = {}
            online_step_probes: dict[str, dict[str, Any]] = {}
            for waypoint_name, waypoint_position, translation_cap in waypoint_specs:
                pose_world = self._build_world_pose(
                    waypoint_position, candidate_rotation
                )
                reachability = self._probe_world_pose_reachability(pose_world)
                waypoint_reachability[waypoint_name] = reachability
                waypoint_ik[waypoint_name] = str(reachability["ik"])
                waypoint_errors[waypoint_name] = reachability["error"]
                online_step_probes[waypoint_name] = self._probe_reset_seed_step_scale(
                    waypoint_position,
                    candidate_rotation,
                    translation_cap,
                )

            accepted_scales = [
                online_step_probes[name]["accepted_scale"]
                for name, _position, _cap in waypoint_specs
            ]
            all_online_probes_feasible = all(
                scale is not None for scale in accepted_scales
            )
            all_waypoints_ik_ok = all(
                waypoint_ik[name] == "ok" for name, _position, _cap in waypoint_specs
            )
            margin_entries = [
                (
                    float(waypoint_reachability[name]["joint_limit_margin_fraction"]),
                    name,
                    waypoint_reachability[name]["joint_limit_margin_joint"],
                )
                for name, _position, _cap in waypoint_specs
                if waypoint_reachability[name]["joint_limit_margin_fraction"]
                is not None
            ]
            limiting_margin = min(
                margin_entries, default=None, key=lambda item: item[0]
            )
            joint_limit_margin_fraction = (
                None if limiting_margin is None else limiting_margin[0]
            )
            all_waypoints_within_limits = all(
                bool(waypoint_reachability[name]["within_joint_limits"])
                for name, _position, _cap in waypoint_specs
            )
            joint_margin_ok = bool(
                all_waypoints_ik_ok
                and all_waypoints_within_limits
                and joint_limit_margin_fraction is not None
                and joint_limit_margin_fraction
                >= self.config.minimum_joint_limit_margin_fraction
            )
            planner_reachable_proxy = bool(
                joint_margin_ok and all_online_probes_feasible
            )
            candidate_reports.append(
                {
                    "strategy": strategy,
                    "approach_axis_world": approach_axis_world.tolist(),
                    # Diagnostic only: this is the natural target's existing
                    # world-down tilt, not a requested or selected tilt.
                    "approach_tilt_deg": float(np.rad2deg(approach_tilt_rad)),
                    # Flat per-waypoint fields for the diagnostics.
                    "pregrasp_ik": waypoint_ik["pregrasp"],
                    "descend_midpoint_ik": waypoint_ik["descend_midpoint"],
                    "grasp_ik": waypoint_ik["grasp"],
                    "pregrasp_error": waypoint_errors["pregrasp"],
                    "descend_midpoint_error": waypoint_errors["descend_midpoint"],
                    "grasp_error": waypoint_errors["grasp"],
                    "all_waypoints_ik_ok": all_waypoints_ik_ok,
                    "waypoint_reachability": waypoint_reachability,
                    "all_waypoints_within_joint_limits": (all_waypoints_within_limits),
                    "joint_limit_margin_fraction": joint_limit_margin_fraction,
                    "joint_limit_margin_waypoint": (
                        None if limiting_margin is None else limiting_margin[1]
                    ),
                    "joint_limit_margin_joint": (
                        None if limiting_margin is None else limiting_margin[2]
                    ),
                    "joint_limit_margin_ok": joint_margin_ok,
                    "online_step_probes": online_step_probes,
                    "all_online_step_probes_feasible": all_online_probes_feasible,
                    "planner_reachable_proxy": planner_reachable_proxy,
                    "predicted_online_ik_rejections": int(
                        sum(
                            online_step_probes[name]["predicted_rejections"]
                            for name, _position, _cap in waypoint_specs
                        )
                    ),
                    "min_predicted_accepted_scale": (
                        float(min(accepted_scales))
                        if all_online_probes_feasible
                        else None
                    ),
                    "mean_predicted_accepted_scale": float(
                        np.mean(
                            [
                                0.0 if scale is None else scale
                                for scale in accepted_scales
                            ]
                        )
                    ),
                }
            )

        endpoint_feasible_indices = [
            index
            for index, report in enumerate(candidate_reports)
            if report["pregrasp_ik"] == "ok" and report["grasp_ik"] == "ok"
        ]
        if endpoint_feasible_indices:
            selection_pool = endpoint_feasible_indices
            selection_pool_reason = "pregrasp_and_grasp_ik_ok"
        else:
            # Preserve a best-effort bounded probe if reset-seed IK cannot solve
            # both endpoints for any yaw.  The path/backoff score below still
            # avoids reverting blindly to the unmodified reset wrist.
            endpoint_ok_counts = [
                int(report["pregrasp_ik"] == "ok") + int(report["grasp_ik"] == "ok")
                for report in candidate_reports
            ]
            best_endpoint_ok_count = max(endpoint_ok_counts)
            selection_pool = [
                index
                for index, count in enumerate(endpoint_ok_counts)
                if count == best_endpoint_ok_count
            ]
            selection_pool_reason = (
                f"fallback_max_endpoint_ik_ok_{best_endpoint_ok_count}_of_2"
            )

        def candidate_conditioning_rank(index: int) -> tuple[Any, ...]:
            report = candidate_reports[index]
            min_scale = report["min_predicted_accepted_scale"]
            return (
                int(report["all_waypoints_ik_ok"]),
                int(report["all_online_step_probes_feasible"]),
                -int(report["predicted_online_ik_rejections"]),
                0.0 if min_scale is None else float(min_scale),
                float(report["mean_predicted_accepted_scale"]),
                -index,
            )

        selected_index = max(selection_pool, key=candidate_conditioning_rank)
        self.orientation_strategy, self._target_rotation_world = orientation_candidates[
            selected_index
        ]
        selected_report = candidate_reports[selected_index]
        pregrasp_ik = selected_report["pregrasp_ik"]
        descend_midpoint_ik = selected_report["descend_midpoint_ik"]
        grasp_ik = selected_report["grasp_ik"]
        pregrasp_ik_error = selected_report["pregrasp_error"]
        descend_midpoint_ik_error = selected_report["descend_midpoint_error"]
        grasp_ik_error = selected_report["grasp_error"]

        closing_world = self._choose_closing_axis_world(
            state_env, local_bbox_size, exact_bbox
        )
        topdown_pregrasp_pose_world = state_env.agent.build_grasp_pose(
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
            closing_world,
            pregrasp_target_world,
        )
        topdown_grasp_pose_world = state_env.agent.build_grasp_pose(
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
            closing_world,
            grasp_target_world,
        )
        topdown_pregrasp_ik, topdown_pregrasp_ik_error = self._probe_world_pose_ik(
            topdown_pregrasp_pose_world
        )
        topdown_grasp_ik, topdown_grasp_ik_error = self._probe_world_pose_ik(
            topdown_grasp_pose_world
        )
        self._ik_diagnostics = {
            "api": "agent.controller.controllers.arm.compute_ik",
            "probe_seed": "episode_reset_qpos",
            "input_frame": "robot_base",
            "build_grasp_pose_input_frame": "world",
            "orientation_strategy": self.orientation_strategy,
            "orientation_selection_pool": selection_pool_reason,
            "selected_approach_tilt_deg": selected_report["approach_tilt_deg"],
            "selected_joint_limit_margin_fraction": selected_report[
                "joint_limit_margin_fraction"
            ],
            "selected_joint_limit_margin_waypoint": selected_report[
                "joint_limit_margin_waypoint"
            ],
            "selected_joint_limit_margin_joint": selected_report[
                "joint_limit_margin_joint"
            ],
            "orientation_selection_rank": {
                "all_waypoints_ik_ok": bool(selected_report["all_waypoints_ik_ok"]),
                "all_online_step_probes_feasible": bool(
                    selected_report["all_online_step_probes_feasible"]
                ),
                "predicted_online_ik_rejections": int(
                    selected_report["predicted_online_ik_rejections"]
                ),
                "min_predicted_accepted_scale": selected_report[
                    "min_predicted_accepted_scale"
                ],
                "joint_limit_margin_fraction": selected_report[
                    "joint_limit_margin_fraction"
                ],
                "joint_limit_margin_ok": bool(selected_report["joint_limit_margin_ok"]),
                "planner_reachable_proxy": bool(
                    selected_report["planner_reachable_proxy"]
                ),
            },
            "pregrasp_ik": pregrasp_ik,
            "descend_midpoint_ik": descend_midpoint_ik,
            "grasp_ik": grasp_ik,
            "orientation_candidates": candidate_reports,
            "topdown_pregrasp_ik": topdown_pregrasp_ik,
            "topdown_grasp_ik": topdown_grasp_ik,
            "errors": {
                "pregrasp": pregrasp_ik_error,
                "descend_midpoint": descend_midpoint_ik_error,
                "grasp": grasp_ik_error,
                "topdown_pregrasp": topdown_pregrasp_ik_error,
                "topdown_grasp": topdown_grasp_ik_error,
            },
        }
        self._record_tracking()

    def _pregrasp_target_world(self) -> np.ndarray:
        assert self._env is not None
        obj_com = np.asarray(self._env.obj_pose.p, dtype=np.float64)
        target = obj_com.copy()
        target[2] = (
            obj_com[2]
            + self.object_top_offset_from_com_m
            + self.config.approach_clearance_m
        )
        return target

    def _grasp_target_world(self) -> np.ndarray:
        assert self._env is not None
        obj_com = np.asarray(self._env.obj_pose.p, dtype=np.float64)
        target = obj_com.copy()
        target[2] = obj_com[2] + (
            self.config.grasp_height_fraction_of_half_height * self.object_half_height_m
        )
        return target

    def _current_approach_axis_world(self) -> np.ndarray:
        assert self._env is not None
        current_world = self._rotation_from_wxyz(self._env.tcp.pose.q)
        return self._unit_vector(
            current_world.apply(np.array([0.0, 0.0, 1.0], dtype=np.float64))
        )

    def _approach_axis_error_rad(self) -> float:
        """Return live gripper-local +z tilt from world down, independent of yaw."""

        return self._angle_between_rad(
            self._current_approach_axis_world(),
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
        )

    def _orientation_error_rad(self) -> float:
        assert self._env is not None
        assert self._target_rotation_world is not None
        current_world = self._rotation_from_wxyz(self._env.tcp.pose.q)
        base_world = self._rotation_from_wxyz(self._env.agent.robot.pose.q)
        current_base = base_world.inv() * current_world
        target_base = base_world.inv() * self._target_rotation_world
        delta_base = target_base * current_base.inv()
        return float(delta_base.magnitude())

    def _position_error_m(self, target_world: np.ndarray) -> float:
        assert self._env is not None
        tcp_world = np.asarray(self._env.tcp.pose.p, dtype=np.float64)
        return float(np.linalg.norm(np.asarray(target_world) - tcp_world))

    def _transition(self, phase: Phase) -> None:
        assert self._env is not None
        self.phase = phase
        self.phase_steps = 0
        self._settled_steps = 0
        if phase == Phase.LIFT:
            tcp_world = np.asarray(self._env.tcp.pose.p, dtype=np.float64)
            self._lift_target_world = tcp_world + np.array(
                [0.0, 0.0, self.config.lift_height_m], dtype=np.float64
            )
        self._record_tracking()

    def _fail(self, reason: str) -> None:
        self.phase = Phase.FAILED
        self.phase_steps = 0
        self._settled_steps = 0
        self.failure_reason = reason

    def _advance_completed_phases(self) -> None:
        """Advance all already-satisfied waypoints without consuming a step."""

        assert self._env is not None
        for _ in range(5):
            if self.phase == Phase.PRE_GRASP:
                if (
                    self._position_error_m(self._pregrasp_target_world())
                    <= self.config.pregrasp_position_tolerance_m
                ):
                    self._transition(Phase.ALIGN)
                    continue

            elif self.phase == Phase.ALIGN:
                aligned = (
                    self._position_error_m(self._pregrasp_target_world())
                    <= self.config.waypoint_position_tolerance_m
                    and self._orientation_error_rad()
                    <= self.config.orientation_tolerance_rad
                )
                self._settled_steps = self._settled_steps + 1 if aligned else 0
                if self._settled_steps >= self.config.settle_steps:
                    self._transition(Phase.DESCEND)
                    continue

            elif self.phase == Phase.DESCEND:
                settled = (
                    self._position_error_m(self._grasp_target_world())
                    <= self.config.waypoint_position_tolerance_m
                    and self._orientation_error_rad()
                    <= self.config.orientation_tolerance_rad
                )
                self._settled_steps = self._settled_steps + 1 if settled else 0
                if self._settled_steps >= self.config.settle_steps:
                    self._transition(Phase.GRASP)
                    continue

            elif self.phase == Phase.GRASP:
                is_grasped = bool(
                    self._env.agent.check_grasp(self._env.obj, max_angle=80)
                )
                consecutive = int(self._env.consecutive_grasp)
                if is_grasped and consecutive >= self.config.grasp_confirm_steps:
                    self._grasp_confirmed = True
                    self._transition(Phase.LIFT)
                    continue
            break

    def _phase_command_target(
        self,
    ) -> tuple[np.ndarray, Optional[Rotation], float, float]:
        """Return target position, target rotation, gripper, translation cap."""

        if self.phase == Phase.PRE_GRASP:
            return (
                self._pregrasp_target_world(),
                None,
                self.config.gripper_open,
                self.config.max_translation_step_m,
            )
        if self.phase == Phase.ALIGN:
            return (
                self._pregrasp_target_world(),
                self._target_rotation_world,
                self.config.gripper_open,
                self.config.max_hold_step_m,
            )
        if self.phase == Phase.DESCEND:
            return (
                self._grasp_target_world(),
                self._target_rotation_world,
                self.config.gripper_open,
                self.config.max_descend_step_m,
            )
        if self.phase == Phase.GRASP:
            return (
                self._grasp_target_world(),
                self._target_rotation_world,
                self.config.gripper_close,
                self.config.max_hold_step_m,
            )
        if self.phase == Phase.LIFT:
            assert self._lift_target_world is not None
            return (
                self._lift_target_world,
                self._target_rotation_world,
                self.config.gripper_close,
                self.config.max_translation_step_m,
            )
        raise RuntimeError(f"No waypoint command for phase {self.phase}")

    def _arm_delta_has_ik(self, arm_delta: np.ndarray) -> bool:
        """Check the exact measured-relative pose the native controller will use."""

        status, error = self._probe_arm_delta_ik(arm_delta)
        if error is not None:
            self._last_online_ik_error = error
        return status == "ok"

    def _make_action(
        self,
        target_position_world: np.ndarray,
        target_rotation_world: Optional[Rotation],
        gripper: float,
        translation_cap_m: float,
    ) -> np.ndarray:
        assert self._env is not None
        desired_arm_delta = self._desired_arm_delta(
            target_position_world,
            target_rotation_world,
            translation_cap_m,
        )
        accepted_arm_delta: Optional[np.ndarray] = None
        accepted_scale: Optional[float] = None
        for scale in self.IK_BACKOFF_SCALES:
            candidate = desired_arm_delta * scale
            self._online_ik_attempts += 1
            if self._arm_delta_has_ik(candidate):
                accepted_arm_delta = candidate
                accepted_scale = scale
                break
            self._online_ik_rejections += 1

        if accepted_arm_delta is None:
            # The native controller would silently replace a failed IK result
            # with its starting qpos.  Emit the equivalent arm hold explicitly
            # while preserving the phase's gripper command and timeout.
            self._online_ik_all_failed += 1
            accepted_arm_delta = np.zeros(6, dtype=np.float64)
        else:
            if self._min_accepted_ik_scale is None:
                self._min_accepted_ik_scale = accepted_scale
            else:
                assert accepted_scale is not None
                self._min_accepted_ik_scale = min(
                    self._min_accepted_ik_scale, accepted_scale
                )

        action = np.concatenate(
            [accepted_arm_delta, np.array([gripper], dtype=np.float64)]
        ).astype(np.float32)
        if action.shape != (7,) or not np.all(np.isfinite(action)):
            raise ValueError(f"Invalid scripted action: {action}")
        return action

    def _stationary_action(self) -> np.ndarray:
        # A zero target-delta repeats the gripper's last target in the frozen
        # controller.  Before grasp, keep commanding open for collision safety.
        gripper = 0.0 if self._grasp_confirmed else self.config.gripper_open
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, gripper], dtype=np.float32)

    def act(self, env: Any, obs: Any) -> np.ndarray:
        """Return one native 7-D env action; ``obs`` is deliberately unused."""

        del obs
        if self._env is None:
            raise RuntimeError("reset(env) must be called before act(env, obs)")
        if self._unwrap(env) is not self._env:
            raise ValueError("act() received a different environment than reset()")
        if self.phase == Phase.FAILED:
            self.total_steps += 1
            return self._stationary_action()

        self._record_tracking()
        self._advance_completed_phases()
        if self.phase == Phase.FAILED:
            self.total_steps += 1
            return self._stationary_action()

        budget = self.PHASE_BUDGETS[self.phase]
        if self.phase_steps >= budget:
            timed_out_phase = self.phase.value
            self._fail(f"phase_timeout:{timed_out_phase}:budget={budget}")
            self.total_steps += 1
            return self._stationary_action()

        target_position, target_rotation, gripper, translation_cap = (
            self._phase_command_target()
        )
        action = self._make_action(
            target_position,
            target_rotation,
            gripper,
            translation_cap,
        )
        self.phase_steps += 1
        self.total_steps += 1
        return action

    def diagnostics(self) -> dict[str, Any]:
        """Small JSON-safe snapshot of the controller state."""

        self._record_tracking()
        return {
            "phase": self.phase.value,
            "phase_steps": int(self.phase_steps),
            "total_steps": int(self.total_steps),
            "failure_reason": self.failure_reason,
            "grasp_confirmed": bool(self._grasp_confirmed),
            "bbox_source": self.bbox_source,
            "object_half_height_m": float(self.object_half_height_m),
            "object_top_offset_from_com_m": float(self.object_top_offset_from_com_m),
            "orientation_strategy": self.orientation_strategy,
            "ik": self._ik_diagnostics,
            "online_ik": {
                "attempts": int(self._online_ik_attempts),
                "rejections": int(self._online_ik_rejections),
                "all_scales_failed": int(self._online_ik_all_failed),
                "min_accepted_scale": self._min_accepted_ik_scale,
                "last_error": self._last_online_ik_error,
            },
            "tracking": self._tracking,
        }
