import json
import os
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

import record_reference_demos as recorder


pytestmark = pytest.mark.timeout(30)


RESULT_KEYS = {
    "success",
    "steps",
    "saved_frames",
    "retries",
    "target_body",
    "basket",
    "eef_site",
    "last_action",
    "phase_history",
}
ROW_KEYS = {
    "arm",
    "dataset_episode_index",
    "task",
    "dx",
    "dy",
    "init_index",
    "language",
    "bddl",
} | RESULT_KEYS


class FakeEnv:
    def __init__(self, cell):
        self.cell = cell
        self.closed = False

    def close(self):
        self.closed = True


class FakeScriptedReference:
    DY_GRID = [0.0]

    def __init__(self, dx_grid, init_state_count):
        self.DX_GRID = list(dx_grid)
        self.init_state_count = init_state_count
        self.envs = []

    @staticmethod
    def as_float(value):
        return float(value)

    def load_task_and_states(self, _args):
        cell = (float(os.environ["RS_DX"]), float(os.environ["RS_DY"]))
        env = FakeEnv(cell)
        self.envs.append(env)
        init_states = np.arange(self.init_state_count, dtype=np.int64).reshape(-1, 1)
        return env, "fake task", init_states, "fake.bddl"


class FakeDataset:
    def __init__(self):
        self.save_calls = 0
        self.clear_calls = 0
        self.finalize_calls = 0
        self.pending_init_indices = []
        self.saved_init_indices = []

    def save_episode(self):
        self.save_calls += 1
        self.saved_init_indices.append(list(self.pending_init_indices))
        self.pending_init_indices.clear()

    def clear_episode_buffer(self):
        self.clear_calls += 1
        self.pending_init_indices.clear()

    def has_pending_frames(self):
        return bool(self.pending_init_indices)

    def finalize(self):
        self.finalize_calls += 1


def result(success):
    return {
        "success": bool(success),
        "steps": 1,
        "saved_frames": 1,
        "retries": 0,
        "target_body": "target",
        "basket": "basket",
        "eef_site": "eef",
        "last_action": [0.0] * 7,
        "phase_history": [["HOVER", 0]],
    }


def run_fake_recorder(
    monkeypatch,
    tmp_path,
    *,
    arm,
    episodes,
    max_attempts,
    dx_grid,
    init_state_count,
    succeeds,
):
    root = tmp_path / f"{arm}_dataset"
    args = SimpleNamespace(
        arm=arm,
        root=str(root),
        repo_id=f"test/{arm}",
        episodes=episodes,
        task=5,
        rs_idx=10,
        camera_size=256,
        fps=10.0,
        overwrite=False,
        allow_failures=False,
        max_attempts=max_attempts,
    )
    sr = FakeScriptedReference(dx_grid, init_state_count)
    dataset = FakeDataset()

    class FakeLeRobotDataset:
        @classmethod
        def create(cls, **_kwargs):
            return dataset

    lerobot_package = types.ModuleType("lerobot")
    lerobot_package.__path__ = []
    datasets_package = types.ModuleType("lerobot.datasets")
    datasets_package.__path__ = []
    dataset_module = types.ModuleType("lerobot.datasets.lerobot_dataset")
    dataset_module.LeRobotDataset = FakeLeRobotDataset
    monkeypatch.setitem(sys.modules, "lerobot", lerobot_package)
    monkeypatch.setitem(sys.modules, "lerobot.datasets", datasets_package)
    monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", dataset_module)

    monkeypatch.setattr(recorder, "parse_args", lambda: args)
    monkeypatch.setattr(recorder, "verify_schema_info", lambda _args: None)
    monkeypatch.setattr(recorder, "load_scripted_reference", lambda: sr)
    monkeypatch.setattr(recorder, "controller_args", lambda parsed: parsed)

    def fake_rollout(_ds, _sr, env, init_state, _cargs, _task):
        init_index = int(np.asarray(init_state).reshape(-1)[0])
        _ds.pending_init_indices.append(init_index)
        return result(succeeds(env.cell, init_index))

    monkeypatch.setattr(recorder, "rollout_and_record", fake_rollout)
    return root, sr, dataset


def test_ordered_init_indices_is_complete_when_stride_is_not_coprime():
    indices = recorder.ordered_init_indices(start_index=3, init_state_count=7)
    assert indices[0] == 3
    assert len(indices) == 7
    assert set(indices) == set(range(7))


def test_broad_cells_rejects_duplicate_canonical_cells():
    sr = FakeScriptedReference([0.0, -0.0], init_state_count=2)
    with pytest.raises(RuntimeError, match="duplicate canonical cells"):
        recorder.broad_cells(sr)


def test_broad_skips_exhausted_candidate_and_tops_up_without_row_schema_drift(
    monkeypatch, tmp_path, capsys
):
    root, sr, dataset = run_fake_recorder(
        monkeypatch,
        tmp_path,
        arm="broad",
        episodes=3,
        max_attempts=2,
        dx_grid=[0.0, 1.0],
        init_state_count=4,
        succeeds=lambda cell, init_index: not (
            cell == (0.0, 0.0) and init_index in {0, 3}
        ),
    )

    recorder.main()

    assert dataset.save_calls == 3
    assert dataset.saved_init_indices == [[1], [2], [3]]
    assert dataset.finalize_calls == 1
    rows = [
        json.loads(line)
        for line in (root / "meta" / "rs_cells.jsonl").read_text().splitlines()
    ]
    assert [row["dataset_episode_index"] for row in rows] == [0, 1, 2]
    assert all(set(row) == ROW_KEYS for row in rows)

    ledger = json.loads(
        (root / "meta" / "broad_coverage_ledger.json").read_text()
    )
    assert ledger["complete"] is True
    assert ledger["requested_episodes"] == 3
    assert ledger["recorded_episodes"] == 3
    assert (ledger["attempted"], ledger["recorded"], ledger["skipped"]) == (5, 3, 2)
    assert ledger["pool"] == {
        "attempted": 5,
        "cells": 2,
        "init_states_per_cell": 4,
        "remaining": 3,
        "total": 8,
    }
    assert ledger["cells"]["0.0,0.0"]["attempted"] == 3
    assert ledger["cells"]["0.0,0.0"]["recorded"] == 1
    assert ledger["cells"]["0.0,0.0"]["skipped"] == 2
    assert ledger["cells"]["0.0,0.0"]["retry_exhaustions"] == 1
    assert ledger["retry_exhaustions"][0]["init_indices_tried"] == [0, 3]
    assert ledger["cells"]["1.0,0.0"]["recorded"] == 2
    assert all(env.closed for env in sr.envs)

    output = capsys.readouterr().out
    assert "RECORD_EPISODE_SKIPPED" in output
    assert "cell=(0.0,0.0) init_indices_tried=[0, 3]" in output


def test_broad_pool_exhaustion_fails_closed_with_written_and_printed_ledger(
    monkeypatch, tmp_path, capsys
):
    root, sr, dataset = run_fake_recorder(
        monkeypatch,
        tmp_path,
        arm="broad",
        episodes=2,
        max_attempts=1,
        dx_grid=[0.0],
        init_state_count=2,
        succeeds=lambda _cell, _init_index: False,
    )

    with pytest.raises(RuntimeError, match="BROAD_REFERENCE_POOL_EXHAUSTED"):
        recorder.main()

    ledger_path = root / "meta" / "broad_coverage_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    assert ledger["complete"] is False
    assert ledger["recorded_episodes"] == 0
    assert (ledger["attempted"], ledger["recorded"], ledger["skipped"]) == (2, 0, 2)
    assert ledger["pool"]["remaining"] == 0
    assert "pool exhausted" in ledger["failure"]
    assert dataset.save_calls == 0
    assert dataset.clear_calls == 2
    assert dataset.finalize_calls == 1
    assert dataset.pending_init_indices == []
    assert all(env.closed for env in sr.envs)
    assert "BROAD_COVERAGE_LEDGER {" in capsys.readouterr().out


def test_broad_unexpected_rollout_error_writes_partial_ledger_and_clears_buffer(
    monkeypatch, tmp_path, capsys
):
    def raise_rollout_error(_cell, _init_index):
        raise ValueError("synthetic rollout error")

    root, sr, dataset = run_fake_recorder(
        monkeypatch,
        tmp_path,
        arm="broad",
        episodes=1,
        max_attempts=1,
        dx_grid=[0.0],
        init_state_count=2,
        succeeds=raise_rollout_error,
    )

    with pytest.raises(ValueError, match="synthetic rollout error"):
        recorder.main()

    ledger = json.loads(
        (root / "meta" / "broad_coverage_ledger.json").read_text()
    )
    assert ledger["complete"] is False
    assert ledger["failure"] == "ValueError: synthetic rollout error"
    assert ledger["aborted_draw"]["init_index"] == 0
    assert ledger["attempted"] == 1
    assert ledger["aborted"] == 1
    assert ledger["pool"]["remaining"] == 1
    assert ledger["cells"]["0.0,0.0"]["aborted_init_indices"] == [0]
    assert dataset.clear_calls == 1
    assert dataset.pending_init_indices == []
    assert dataset.finalize_calls == 1
    assert all(env.closed for env in sr.envs)
    assert "BROAD_COVERAGE_LEDGER {" in capsys.readouterr().out


def test_broad_finalize_error_is_fail_closed_and_prints_ledger(
    monkeypatch, tmp_path, capsys
):
    root, sr, dataset = run_fake_recorder(
        monkeypatch,
        tmp_path,
        arm="broad",
        episodes=1,
        max_attempts=1,
        dx_grid=[0.0],
        init_state_count=2,
        succeeds=lambda _cell, _init_index: True,
    )

    def fail_finalize():
        dataset.finalize_calls += 1
        raise RuntimeError("synthetic finalize error")

    dataset.finalize = fail_finalize
    with pytest.raises(RuntimeError, match="synthetic finalize error"):
        recorder.main()

    ledger = json.loads(
        (root / "meta" / "broad_coverage_ledger.json").read_text()
    )
    assert ledger["complete"] is False
    assert ledger["failure"] == "RuntimeError: synthetic finalize error"
    assert ledger["recorded_episodes"] == 1
    assert dataset.finalize_calls == 1
    assert all(env.closed for env in sr.envs)
    assert "BROAD_COVERAGE_LEDGER {" in capsys.readouterr().out


def test_curated_retry_exhaustion_still_fails_immediately_without_ledger(
    monkeypatch, tmp_path
):
    root, sr, dataset = run_fake_recorder(
        monkeypatch,
        tmp_path,
        arm="curated",
        episodes=2,
        max_attempts=2,
        dx_grid=[0.0],
        init_state_count=3,
        succeeds=lambda _cell, _init_index: False,
    )

    with pytest.raises(RuntimeError, match="REFERENCE_DEMO_FAILURE"):
        recorder.main()

    assert dataset.save_calls == 0
    assert dataset.clear_calls == 2
    assert dataset.finalize_calls == 1
    assert dataset.pending_init_indices == []
    assert not (root / "meta" / "broad_coverage_ledger.json").exists()
    assert all(env.closed for env in sr.envs)
