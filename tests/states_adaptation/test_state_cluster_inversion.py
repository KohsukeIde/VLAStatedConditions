import csv
import json
from pathlib import Path

import numpy as np
import pytest

from certification_data import (
    CANONICAL_CELLS,
    EPISODES_PER_CELL,
    POLICY_ORDER,
    SEEDS,
    default_input_paths,
)
from make_inversion_familywise import build_payload as shipped_familywise_payload
from make_multitask_certification_table import TASK_IDS, default_multitask_paths
from make_multitask_sensitivity import (
    _ci_payload,
    _load_sources,
    paired_bench_contrast,
    paired_field_contrast,
)
from make_state_cluster_inversion import (
    DEFAULT_EPISODES_FILENAME,
    SAMPLING_UNIT,
    StateClusterError,
    build_payloads,
    load_episode_tensors,
    resample_policy_means,
    state_cluster_plan,
    task_bootstrap_statistics,
)


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
EPISODES = RESULTS_DIR / DEFAULT_EPISODES_FILENAME
TEST_REPLICATES = 1_000


@pytest.fixture(scope="module")
def production():
    if not RESULTS_DIR.is_dir():
        pytest.skip("needs per-episode results from a run of experiments/states")
    source = _load_sources(default_input_paths(RESULTS_DIR), default_multitask_paths(RESULTS_DIR))
    return source, load_episode_tensors(EPISODES, source)


def test_episode_block_means_reproduce_every_canonical_row(production):
    source, info = production
    assert info["episode_rows"] == len(TASK_IDS) * len(POLICY_ORDER) * len(SEEDS) * len(
        CANONICAL_CELLS
    ) * EPISODES_PER_CELL
    for task in TASK_IDS:
        for policy in POLICY_ORDER:
            tensor = info["tensors"][str(task)][policy]
            assert tensor.shape == (len(SEEDS), len(CANONICAL_CELLS), EPISODES_PER_CELL)
            assert set(np.unique(tensor)) <= {0.0, 1.0}
            assert np.allclose(tensor.mean(axis=2), source["matrices"][str(task)][policy], atol=1e-12)


def test_loader_refuses_a_block_whose_mean_disagrees_with_the_canonical_row(tmp_path, production):
    source, _ = production
    with EPISODES.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames
    rows[0]["success"] = "0" if rows[0]["success"] == "1" else "1"
    corrupted = tmp_path / "episodes.csv"
    with corrupted.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(StateClusterError, match="disagree with the canonical matrix"):
        load_episode_tensors(corrupted, source)


def test_one_state_draw_is_shared_by_every_policy_cell_and_seed_slot():
    rng = np.random.default_rng(7)
    base = rng.integers(0, 2, size=(len(SEEDS), len(CANONICAL_CELLS), EPISODES_PER_CELL)).astype(float)
    tensors = {policy: base.copy() for policy in POLICY_ORDER}
    plan = state_cluster_plan(np.random.default_rng(11), 200)
    bench, field = task_bootstrap_statistics(tensors, CANONICAL_CELLS[1:4], plan)

    # Paired identity: a policy compared with itself is exactly zero in every replicate.
    assert np.array_equal(bench[:, 0], bench[:, 1])
    assert np.array_equal(field[:, 0], field[:, 1])

    # The vectorised gather equals the literal definition of the plan.
    stack = np.stack([tensors[policy] for policy in POLICY_ORDER])
    means = resample_policy_means(stack, plan, chunk=64)
    for replicate in (0, 57, 199):
        seeds = plan["seed_idx"][replicate]
        states = plan["state_idx"][replicate]
        expected = stack[:, seeds][:, :, :, states].mean(axis=3)
        assert np.array_equal(means[replicate], expected)


def test_repeating_one_state_outcome_across_seeds_and_cells_does_not_shrink_the_interval():
    outcomes = np.array([1.0] * 11 + [0.0] * 9)
    repeated = np.broadcast_to(
        outcomes, (len(SEEDS), len(CANONICAL_CELLS), EPISODES_PER_CELL)
    ).copy()
    tensors = {policy: repeated for policy in POLICY_ORDER}
    tensors[POLICY_ORDER[1]] = np.zeros_like(repeated)
    plan = state_cluster_plan(np.random.default_rng(3), 5_000)
    bench, field = task_bootstrap_statistics(tensors, CANONICAL_CELLS[1:], plan)
    contrast = bench[:, 0] - bench[:, 1]

    # Duplicate invariance: three seeds x six cells of copies reproduce the plain
    # 20-state bootstrap exactly, replicate by replicate.
    plain = outcomes[plan["state_idx"]].mean(axis=1)
    assert np.allclose(contrast, plain)
    assert np.allclose(field[:, 0] - field[:, 1], plain)
    interval, _ = _ci_payload(contrast)
    assert interval[0] < 0.55 - 0.15 and interval[1] > 0.55 + 0.15

    # The shipped design sees identical seed rows and identical cell columns, so
    # it reports a zero-width interval for the same data.
    matrix = repeated.mean(axis=2)
    zeros = np.zeros_like(matrix)
    assert paired_bench_contrast(matrix, zeros)["ci_95"] == [0.55, 0.55]
    assert paired_field_contrast(matrix, zeros, CANONICAL_CELLS[1:])["ci_95"] == [0.55, 0.55]


def test_the_shipped_generators_resample_seed_labels_and_cells_not_states():
    matrix = np.arange(len(SEEDS) * len(CANONICAL_CELLS), dtype=float).reshape(
        len(SEEDS), len(CANONICAL_CELLS)
    ) / 20.0
    other = np.zeros_like(matrix)
    assert paired_bench_contrast(matrix, other)["bootstrap_draws"] == len(SEEDS) ** len(SEEDS)
    cells = CANONICAL_CELLS[1:5]
    assert paired_field_contrast(matrix, other, cells)["bootstrap_draws"] == len(cells) ** len(cells)


def test_state_cluster_payload_keeps_every_point_estimate_and_declares_its_unit(production):
    source, info = production
    shipped = json.loads((RESULTS_DIR / "inversion_multiplicity.json").read_text())
    shipped_contrasts = json.loads((RESULTS_DIR / "field_contrast_intervals.json").read_text())
    payloads = build_payloads(
        source,
        info,
        replicates=TEST_REPLICATES,
        random_seed=5,
        before_familywise=shipped,
        before_contrasts=shipped_contrasts,
    )
    familywise = payloads["familywise"]
    assert familywise["metadata"]["sampling_unit"] == SAMPLING_UNIT
    assert familywise["metadata"]["bootstrap_replicates"] == TEST_REPLICATES
    assert familywise["before_after"]["point_estimates_identical"] is True
    by_id = {row["id"]: row for row in shipped["contrasts"]}
    assert len(familywise["contrasts"]) == 60
    for row in familywise["contrasts"]:
        old = by_id[row["id"]]
        for metric in ("bench", "reference_reached_field"):
            assert row[metric]["point_estimate"] == old[metric]["point_estimate"]
            assert row[metric]["cell_seed_design_rowwise_ci_95"] == old[metric]["rowwise_ci_95"]
            assert "_point_estimate_unrounded" not in row[metric]
    assert set(row["id"] for row in familywise["candidates"]) == set(
        row["id"] for row in shipped["candidates"]
    )
    contrasts = payloads["field_contrasts"]
    assert contrasts["metadata"]["sampling_unit"] == SAMPLING_UNIT
    assert contrasts["before_after"]["point_estimates_identical"] is True
    assert payloads["tau"]["records"] == json.loads(
        (RESULTS_DIR / "tau_sensitivity.json").read_text()
    )["records"]


def test_state_cluster_intervals_are_not_narrower_than_the_shipped_bench_intervals(production):
    source, info = production
    payloads = build_payloads(source, info, replicates=TEST_REPLICATES, random_seed=5)
    widths = []
    for row in payloads["familywise"]["contrasts"]:
        old = row["bench"]["cell_seed_design_rowwise_ci_95"]
        new = row["bench"]["rowwise_ci_95"]
        widths.append((new[1] - new[0]) - (old[1] - old[0]))
    # On the real data the benchmark side gains state-sampling variance that the
    # three-seed-label enumeration never saw: the median width must grow.
    assert np.median(widths) > 0.0


def test_shipped_familywise_generator_still_builds_after_the_helper_extraction(production):
    source, _ = production
    payload = shipped_familywise_payload(source, replicates=TEST_REPLICATES, random_seed=5)
    assert payload["summary"]["total_contrasts"] == 60
    assert set(payload["headline_verdicts"]) == {"task2_pi0.5_vs_pi0", "task9_pi0.5_vs_SmolVLA+"}
