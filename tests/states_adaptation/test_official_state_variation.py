"""What the official initial states vary: the measurement behind a paper number.

`scripts/official_state_variation.py` produces the claim that the object the
off-support construction displaces is pinned across the benchmark's own initial
states in 6 of the 10 LIBERO-Object tasks, moves at most 0.0194 m anywhere, and
that no object varies in height in any task. The number reaches the manuscript,
so the reporting layer is tested here.

Everything runs without LIBERO: `block_report` and `render_markdown` are pure
functions over a state matrix, and the three real cached banks are used as a
regression fixture where they are present.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
REAL_STATE_MAPS = REPO / "experiments" / "states" / "results" / "state_maps"


def _load_module():
    path = REPO / "experiments" / "states" / "official_state_variation.py"
    spec = importlib.util.spec_from_file_location("official_state_variation", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


osv = _load_module()


def _bank(n_states: int = 50, n_blocks: int = 3, rs_idx: int = 10) -> np.ndarray:
    """A synthetic bank: arm columns then `n_blocks` seven-column pose blocks."""
    rng = np.random.default_rng(20260903)
    width = rs_idx + n_blocks * osv.BLOCK_WIDTH
    bank = np.zeros((n_states, width), dtype=np.float64)
    bank[:, :rs_idx] = rng.normal(size=(n_states, rs_idx))
    for b in range(n_blocks):
        start = rs_idx + b * osv.BLOCK_WIDTH
        bank[:, start : start + osv.BLOCK_WIDTH] = rng.normal(size=osv.BLOCK_WIDTH)
    return bank


# --------------------------------------------------------------------------- #
# A block is constant only when it really does not move
# --------------------------------------------------------------------------- #


def test_all_blocks_constant_when_nothing_moves():
    bank = _bank()
    blocks = osv.block_report(bank, rs_idx=10)
    assert len(blocks) == 3
    assert all(b["constant"] for b in blocks)
    assert not any(b["varies_in_z"] for b in blocks)
    assert blocks[0]["is_shift_target"] is True
    assert all(b["is_shift_target"] is False for b in blocks[1:])


def test_in_plane_motion_is_detected_and_z_is_not_claimed():
    bank = _bank()
    bank[:, 17] += np.linspace(0.0, 0.03, bank.shape[0])  # second block, x only
    blocks = osv.block_report(bank, rs_idx=10)
    assert blocks[0]["constant"] is True
    assert blocks[1]["constant"] is False
    assert blocks[1]["varies_in_z"] is False
    assert blocks[1]["xyz_range_m"][0] == pytest.approx(0.03, abs=1e-12)
    assert blocks[1]["xyz_range_m"][2] == 0.0


def test_vertical_motion_is_reported_separately():
    bank = _bank()
    bank[:, 12] += np.linspace(0.0, 0.01, bank.shape[0])  # first block, z
    blocks = osv.block_report(bank, rs_idx=10)
    assert blocks[0]["constant"] is False
    assert blocks[0]["varies_in_z"] is True


def test_motion_below_tolerance_is_not_called_movement():
    """Float round-off must not be reported as the benchmark varying an object."""
    bank = _bank()
    bank[:, 10] += np.linspace(0.0, osv.CONSTANT_TOL / 10.0, bank.shape[0])
    blocks = osv.block_report(bank, rs_idx=10)
    assert blocks[0]["constant"] is True


def test_a_displacement_at_the_reported_scale_is_called_movement():
    """The smallest real displacement the campaign reports is ~0.0088 m."""
    bank = _bank()
    bank[:, 10] += np.linspace(0.0, 0.0088, bank.shape[0])
    blocks = osv.block_report(bank, rs_idx=10)
    assert blocks[0]["constant"] is False
    assert blocks[0]["xyz_range_m"][0] == pytest.approx(0.0088, abs=1e-12)


def test_a_trailing_partial_block_is_not_reported_as_a_pose():
    """A state vector whose tail is shorter than a pose block must not invent one."""
    bank = _bank(n_blocks=2)
    bank = np.concatenate([bank, np.zeros((bank.shape[0], 2))], axis=1)
    blocks = osv.block_report(bank, rs_idx=10)
    assert len(blocks) == 2


# --------------------------------------------------------------------------- #
# The rendered summary must not overstate the measurement
# --------------------------------------------------------------------------- #


def _payload(task_records):
    return {
        "generated_utc": "2026-09-03T00:00:00+00:00",
        "host": "test",
        "rs_idx": 10,
        "smallest_registered_cell_m": 0.04,
        "tasks": task_records,
    }


def _record(task, pinned, target_range, any_z=False):
    return {
        "task": task,
        "n_official_states": 50,
        "n_pose_blocks": 14,
        "n_varying_blocks": 0 if pinned else 1,
        "target_block_constant": pinned,
        "target_xyz_range_m": target_range,
        "max_in_plane_range_m": max(target_range[0], target_range[1], 0.0295),
        "any_block_varies_in_z": any_z,
    }


def test_summary_counts_pinned_tasks_and_does_not_round_up_to_all():
    rows = [_record(t, t % 2 == 0, [0.0, 0.0, 0.0] if t % 2 == 0 else [0.01, 0.01, 0.0])
            for t in range(10)]
    text = osv.render_markdown(_payload(rows))
    assert "**5 of 10 tasks**" in text
    assert "10 of 10" not in text.split("Displaced object pinned")[1].split("\n")[0]


def test_summary_reports_the_largest_displacement_not_an_average():
    rows = [_record(0, False, [0.005, 0.001, 0.0]), _record(1, False, [0.0194, 0.002, 0.0])]
    text = osv.render_markdown(_payload(rows))
    assert "0.0194 m" in text


def test_summary_ratio_compares_against_the_registered_cell():
    rows = [_record(0, False, [0.02, 0.0, 0.0])]
    text = osv.render_markdown(_payload(rows))
    # 0.04 / 0.02 = 2.0
    assert "about 2.0 times" in text


def test_summary_says_displaced_object_not_target_object():
    """The measurement identifies a column, not a task's named object."""
    rows = [_record(0, True, [0.0, 0.0, 0.0])]
    text = osv.render_markdown(_payload(rows))
    assert "Displaced object pinned" in text
    assert "target object" not in text.lower()


def test_vertical_variation_is_reported_when_present():
    rows = [_record(0, True, [0.0, 0.0, 0.0], any_z=True),
            _record(1, True, [0.0, 0.0, 0.0], any_z=False)]
    text = osv.render_markdown(_payload(rows))
    assert "**1 of 2 tasks**" in text


# --------------------------------------------------------------------------- #
# Regression against the real cached banks
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not REAL_STATE_MAPS.exists(), reason="cached state maps absent")
@pytest.mark.parametrize("task", (0, 5, 8))
def test_real_campaign_tasks_have_a_pinned_displaced_object(task):
    """The three tasks the campaign studies: the displaced object never moves."""
    states = np.load(REAL_STATE_MAPS / ("libero_object_task%d.states.npy" % task))
    blocks = osv.block_report(np.asarray(states, dtype=np.float64), rs_idx=10)
    assert blocks[0]["constant"] is True, "task %d displaced object moved" % task
    assert not any(b["varies_in_z"] for b in blocks), "task %d varies in height" % task
    assert 1 <= sum(0 if b["constant"] else 1 for b in blocks) < len(blocks), (
        "task %d: expected some but not all pose blocks to move" % task
    )
