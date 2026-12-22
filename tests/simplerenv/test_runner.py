from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_episodes as runner
from common import ContractError
from run_episodes import InfraRefusal, _load_reference_class, contiguous_groups


RUNNER_PATH = Path(runner.__file__).resolve()


def test_import_does_not_load_the_simulator() -> None:
    assert "simpler_env" not in sys.modules
    assert "sapien" not in sys.modules
    assert "tensorflow" not in sys.modules


def test_help_works_without_a_simulator() -> None:
    completed = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--stage {parity,reference,field,all}" in completed.stdout
    assert "--dry-run" in completed.stdout


def test_dry_run_lists_the_selected_episodes(capsys: pytest.CaptureFixture[str]) -> None:
    assert runner.main(["--stage", "reference", "--start", "0", "--end", "14", "--dry-run"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1] == "DRY_RUN episodes=14 worker_groups=1"
    body = lines[1:-1]
    assert len(body) == 14
    assert all("stage1_reference" in line and "scripted_reference" in line for line in body)
    assert runner.main(["--stage", "field", "--dry-run"]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == (
        "DRY_RUN episodes=1344 worker_groups=28"
    )


def test_bad_slice_is_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    assert runner.main(["--stage", "reference", "--start", "5", "--end", "5", "--dry-run"]) == 2
    assert "not a non-empty range" in capsys.readouterr().err


def test_constructed_env_horizon_mismatch_is_infrastructure() -> None:
    env = SimpleNamespace(spec=SimpleNamespace(max_episode_steps=79))

    with pytest.raises(
        InfraRefusal,
        match=(
            r"spec\.max_episode_steps does not match the episode horizon: "
            r"got 79, expected 80"
        ),
    ):
        runner._assert_episode_horizon(env, 80)


def test_worker_horizon_mismatch_stops_before_any_episode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    episode = {
        "episode_id": "episode",
        "policy_id": "p",
        "policy_rng_seed": 0,
        "orientation": "upright",
        "urdf_id": "None",
        "control_freq": 3,
        "sim_freq": 501,
        "max_episode_steps": 80,
    }
    spec = {
        "episodes": [episode],
        "simplerenv_dir": str(tmp_path),
        "rgb_overlay_path": "unused.png",
        "results_jsonl": str(tmp_path / "results.jsonl"),
    }
    env = SimpleNamespace(
        spec=SimpleNamespace(max_episode_steps=79),
        close=lambda: None,
    )
    episode_calls: list[str] = []
    monkeypatch.setattr(runner, "load_json_strict", lambda _path: spec)
    monkeypatch.setattr(runner.os, "chdir", lambda _path: None)
    monkeypatch.setattr(
        runner, "_load_policy", lambda _spec, _episode: {"kind": "reference"}
    )
    monkeypatch.setattr(runner, "_build_env", lambda *_args: env)
    monkeypatch.setattr(
        runner,
        "_run_episode",
        lambda *_args: episode_calls.append("called") or {},
    )
    args = SimpleNamespace(worker_spec=tmp_path / "worker.json")

    assert runner.worker_main(args) == runner.EXIT_WORKER_FAILED
    assert episode_calls == []
    assert "spec.max_episode_steps does not match" in capsys.readouterr().err
    assert not (tmp_path / "results.jsonl").exists()


def test_worker_appends_one_record_per_episode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    base = {
        "policy_id": "p",
        "policy_rng_seed": 0,
        "orientation": "upright",
        "urdf_id": "None",
        "control_freq": 3,
        "sim_freq": 501,
        "max_episode_steps": 80,
    }
    episodes = [{**base, "episode_id": f"e{i}", "canonical_cell_id": "v0", "base_point_id": "x"} for i in range(3)]
    results_jsonl = tmp_path / "results.jsonl"
    spec = {
        "episodes": episodes,
        "simplerenv_dir": str(tmp_path),
        "rgb_overlay_path": "unused.png",
        "results_jsonl": str(results_jsonl),
    }
    env = SimpleNamespace(spec=SimpleNamespace(max_episode_steps=80), close=lambda: None)
    monkeypatch.setattr(runner, "load_json_strict", lambda _path: spec)
    monkeypatch.setattr(runner.os, "chdir", lambda _path: None)
    monkeypatch.setattr(runner, "_load_policy", lambda _spec, _episode: {"kind": "reference"})
    monkeypatch.setattr(runner, "_build_env", lambda *_args: env)
    monkeypatch.setattr(
        runner,
        "_run_episode",
        lambda _env, _policy, episode: {
            "grasp": True, "lift": False, "success": episode["episode_id"] == "e1", "steps": 7,
        },
    )
    assert runner.worker_main(SimpleNamespace(worker_spec=tmp_path / "w.json")) == 0
    records = [json.loads(line) for line in results_jsonl.read_text().splitlines()]
    assert [record["episode_id"] for record in records] == ["e0", "e1", "e2"]
    assert [record["success"] for record in records] == [False, True, False]
    assert all(record["steps"] == 7 and record["wall_time_seconds"] >= 0 for record in records)
    assert all(record["policy_id"] == "p" for record in records)


def test_contiguous_groups_do_not_cross_policy_seed_or_env_config() -> None:
    base = {
        "policy_id": "p",
        "policy_rng_seed": 0,
        "orientation": "upright",
        "urdf_id": "None",
        "control_freq": 3,
        "sim_freq": 501,
        "max_episode_steps": 80,
    }
    rows = [
        {**base, "episode_id": "a"},
        {**base, "episode_id": "b"},
        {**base, "episode_id": "c", "policy_rng_seed": 2},
    ]
    groups = contiguous_groups(rows)
    assert [[row["episode_id"] for row in group] for group in groups] == [
        ["a", "b"],
        ["c"],
    ]


def test_reference_loader_imports_the_controller_class(tmp_path: Path) -> None:
    controller = tmp_path / "toy_reference_controller.py"
    controller.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass(frozen=True)\n"
        "class ReferenceConfig:\n"
        "    max_steps: int = 80\n"
        "class ScriptedCokeCanReference:\n"
        "    config = ReferenceConfig()\n",
        encoding="utf-8",
    )
    controller_class = _load_reference_class(controller)
    assert controller_class.config.max_steps == 80
    with pytest.raises(FileNotFoundError):
        _load_reference_class(tmp_path / "missing.py")


def test_shipped_reference_controller_loads() -> None:
    controller_class = _load_reference_class(runner.DEFAULT_REFERENCE_CONTROLLER)
    assert controller_class.__name__ == "ScriptedCokeCanReference"
    assert hasattr(controller_class, "act") and hasattr(controller_class, "reset")


def test_verify_tree_reports_mismatch() -> None:
    with pytest.raises(ContractError, match="mismatch"):
        runner._verify_tree("x", "a" * 64, "b" * 64)
    with pytest.raises(ContractError, match="no SHA256"):
        runner._verify_tree("x", "a" * 64, None)
    runner._verify_tree("x", "a" * 64, "a" * 64)
