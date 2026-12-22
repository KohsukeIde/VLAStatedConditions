from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from dataclasses import dataclass
from types import ModuleType

import numpy as np
import pytest
import run_episodes as runner


@dataclass(frozen=True)
class _OfficialStep:
    terminated: bool
    truncated: bool = False
    predicted_terminated: bool = False
    final_subtask: bool = True
    info_success: bool | None = None
    grasped: bool = False
    lifted: bool = False


def _official_fixture_result(
    steps: list[_OfficialStep],
) -> tuple[bool, int]:
    """Mirror official maniskill2_evaluator.py:107,110,114-126."""

    predicted_terminated, done, truncated = False, False, False
    success = False
    is_final_subtask = steps[0].final_subtask
    timestep = 0
    while not (predicted_terminated or truncated):
        step = steps[timestep]
        predicted_terminated = step.predicted_terminated
        if predicted_terminated and not is_final_subtask:
            predicted_terminated = False

        # The official evaluator executes env.step before deciding the outcome,
        # then overwrites (rather than accumulates) success from `done`.
        done, truncated = step.terminated, step.truncated
        success = bool(done)
        timestep += 1
        if timestep < len(steps):
            is_final_subtask = steps[timestep].final_subtask
        elif not (predicted_terminated or truncated):
            raise AssertionError("fixture does not terminate like the official loop")
    return success, timestep


class _FixtureModel:
    def __init__(self, steps: list[_OfficialStep]) -> None:
        self.steps = steps
        self.index = 0

    def reset(self, _task_description: str) -> None:
        self.index = 0

    def step(self, _image: object, _task_description: str) -> tuple[dict, dict]:
        step = self.steps[self.index]
        self.index += 1
        return {}, {
            "terminate_episode": np.asarray(
                [int(step.predicted_terminated)], dtype=np.int32
            ),
            "world_vector": np.zeros(3, dtype=np.float64),
            "rot_axangle": np.zeros(3, dtype=np.float64),
            "gripper": np.zeros(1, dtype=np.float64),
        }


class _FixtureEnv:
    def __init__(self, steps: list[_OfficialStep]) -> None:
        self.steps = steps
        self.index = 0
        self.advance_calls = 0
        self.episode_stats: dict[str, object] = {}
        self.lifted_obj = False
        self.unwrapped = self

    def reset(self, *, seed: int, options: dict) -> tuple[dict, dict]:
        del seed, options
        self.index = 0
        self.advance_calls = 0
        self.episode_stats = {
            "grasped": False,
            "n_lift_significant": 0,
        }
        self.lifted_obj = False
        return {"image": self.index}, {}

    def is_final_subtask(self) -> bool:
        index = min(self.index, len(self.steps) - 1)
        return self.steps[index].final_subtask

    def advance_to_next_subtask(self) -> None:
        self.advance_calls += 1

    def get_language_instruction(self) -> str:
        return "pick the can"

    def step(self, _action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        step = self.steps[self.index]
        self.episode_stats["grasped"] = bool(
            self.episode_stats["grasped"] or step.grasped
        )
        self.episode_stats["n_lift_significant"] = max(
            int(self.episode_stats["n_lift_significant"]),
            int(step.lifted),
        )
        self.lifted_obj = self.lifted_obj or step.lifted
        info = {"episode_stats": dict(self.episode_stats)}
        if step.info_success is not None:
            info["success"] = step.info_success
        self.index += 1
        return (
            {"image": self.index},
            0.0,
            step.terminated,
            step.truncated,
            info,
        )


def _install_observation_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    simpler_env = ModuleType("simpler_env")
    utils = ModuleType("simpler_env.utils")
    env = ModuleType("simpler_env.utils.env")
    observation_utils = ModuleType(
        "simpler_env.utils.env.observation_utils"
    )
    simpler_env.__path__ = []  # type: ignore[attr-defined]
    utils.__path__ = []  # type: ignore[attr-defined]
    env.__path__ = []  # type: ignore[attr-defined]
    observation_utils.get_image_from_maniskill2_obs_dict = (
        lambda _env, observation: observation["image"]
    )
    simpler_env.utils = utils  # type: ignore[attr-defined]
    utils.env = env  # type: ignore[attr-defined]
    env.observation_utils = observation_utils  # type: ignore[attr-defined]
    for name, module in (
        ("simpler_env", simpler_env),
        ("simpler_env.utils", utils),
        ("simpler_env.utils.env", env),
        ("simpler_env.utils.env.observation_utils", observation_utils),
    ):
        monkeypatch.setitem(sys.modules, name, module)


def _run_fixture(
    monkeypatch: pytest.MonkeyPatch,
    steps: list[_OfficialStep],
    *,
    horizon: int | None = None,
) -> tuple[dict, _FixtureEnv]:
    _install_observation_stub(monkeypatch)
    env = _FixtureEnv(steps)
    model = _FixtureModel(steps)
    episode = {
        "env_reset_seed": 7,
        "requested_x_decimal": "0.1",
        "requested_y_decimal": "0.2",
        "max_episode_steps": (
            len(steps) if horizon is None else horizon
        ),
    }
    outcome = runner._run_episode(
        env,
        {"kind": "rt1", "model": model},
        episode,
    )
    return outcome, env


def test_episode_loop_condition_is_exactly_the_official_pair() -> None:
    source = textwrap.dedent(inspect.getsource(runner._run_episode))
    tree = ast.parse(source)
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.While)]
    assert len(loops) == 1
    condition = loops[0].test
    assert isinstance(condition, ast.UnaryOp)
    assert isinstance(condition.op, ast.Not)
    assert isinstance(condition.operand, ast.BoolOp)
    assert isinstance(condition.operand.op, ast.Or)
    assert [
        node.id for node in condition.operand.values if isinstance(node, ast.Name)
    ] == ["predicted_terminated", "truncated"]
    assert all(isinstance(node, ast.Name) for node in condition.operand.values)


def test_episode_loop_has_no_independent_step_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = [
        _OfficialStep(terminated=False),
        _OfficialStep(terminated=True, truncated=True),
    ]
    assert _official_fixture_result(steps) == (True, 2)

    outcome, _env = _run_fixture(monkeypatch, steps, horizon=1)

    assert outcome["success"] is True
    assert outcome["steps"] == 2


def test_intermediate_success_lost_at_final_predicted_step_is_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = [
        _OfficialStep(
            terminated=True,
            predicted_terminated=True,
            final_subtask=False,
            info_success=True,
            grasped=True,
            lifted=True,
        ),
        _OfficialStep(
            terminated=False,
            predicted_terminated=True,
            final_subtask=True,
            info_success=False,
        ),
    ]
    assert _official_fixture_result(steps) == (False, 2)

    outcome, env = _run_fixture(monkeypatch, steps)

    assert outcome == {
        "grasp": True,
        "lift": True,
        "success": False,
        "steps": 2,
    }
    assert env.advance_calls == 1


def test_success_at_final_predicted_step_is_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = [
        _OfficialStep(terminated=False),
        _OfficialStep(
            terminated=True,
            predicted_terminated=True,
            info_success=False,
        ),
    ]
    assert _official_fixture_result(steps) == (True, 2)

    outcome, _env = _run_fixture(monkeypatch, steps)

    assert outcome["success"] is True
    assert outcome["steps"] == 2


@pytest.mark.parametrize("final_terminated", [False, True])
def test_truncated_episode_uses_truncating_steps_terminated_value(
    monkeypatch: pytest.MonkeyPatch,
    final_terminated: bool,
) -> None:
    steps = [
        _OfficialStep(terminated=not final_terminated),
        _OfficialStep(
            terminated=final_terminated,
            truncated=True,
        ),
    ]
    assert _official_fixture_result(steps) == (final_terminated, 2)

    outcome, _env = _run_fixture(monkeypatch, steps)

    assert outcome["success"] is final_terminated
    assert outcome["steps"] == 2
