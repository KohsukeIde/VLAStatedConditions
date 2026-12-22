import hashlib
from pathlib import Path

import pytest

from certification_data import CANONICAL_CELLS, OFF_SUPPORT_CELLS, POLICY_ORDER, SEEDS, default_input_paths
from make_multitask_certification_table import (
    LOWO,
    POLICY_ALIASES,
    TASK_IDS,
    VLAJEPA_WITNESS,
    aggregate_multitask,
    generate_artifacts,
    default_multitask_paths,
    parse_multitask_file,
)


RAW_POLICY_BY_NAME = {display: raw for raw, display in POLICY_ALIASES.items()}
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def _write_multitask_raw(path, task, overrides=None):
    overrides = overrides or {}
    lines = []
    for policy in POLICY_ORDER:
        for seed in SEEDS:
            for cell in CANONICAL_CELLS:
                success = overrides.get((policy, seed, cell), 1.0 if cell == (0.0, 0.0) else 0.0)
                lines.append(
                    f"task={task} policy={RAW_POLICY_BY_NAME[policy]} seed={seed} "
                    f"dx={cell[0]:g} dy={cell[1]:g} | success={success:.3f} | exit=0"
                )
    path.write_text("\n".join(lines) + "\n")


def test_mask_threshold_includes_exactly_point_75_and_excludes_below(tmp_path):
    exact = OFF_SUPPORT_CELLS[0]
    below = OFF_SUPPORT_CELLS[1]
    overrides = {}
    for seed, value in zip(SEEDS, (0.70, 0.75, 0.80)):
        overrides[("VLA-JEPA", seed, exact)] = value
    for seed, value in zip(SEEDS, (0.70, 0.75, 0.75)):
        overrides[("VLA-JEPA", seed, below)] = value
    raw = tmp_path / "task1.txt"
    _write_multitask_raw(raw, 1, overrides)
    task = aggregate_multitask(parse_multitask_file(raw, expected_task=1))
    mask = task["variants"][VLAJEPA_WITNESS]["mask"]
    certified = {(row["dx"], row["dy"]) for row in mask["certified_cells"]}
    assert exact in certified
    assert below not in certified
    exact_decision = next(row for row in mask["cell_decisions"] if row["cell"] == "+4x")
    assert exact_decision["witness_mean"] == 0.75


def test_vlajepa_witness_is_absent_from_its_own_certified_ranking(tmp_path):
    overrides = {
        ("VLA-JEPA", seed, OFF_SUPPORT_CELLS[0]): 0.75 for seed in SEEDS
    }
    raw = tmp_path / "task1.txt"
    _write_multitask_raw(raw, 1, overrides)
    task = aggregate_multitask(parse_multitask_file(raw, expected_task=1))
    ranking = task["variants"][VLAJEPA_WITNESS]["ranking"]
    assert "VLA-JEPA" not in {row["policy"] for row in ranking}
    assert task["variants"][VLAJEPA_WITNESS]["label"] == "witness-excluded"


def test_lowo_never_uses_the_target_policy_as_its_witness(tmp_path):
    self_only_cell = OFF_SUPPORT_CELLS[2]
    overrides = {
        ("pi0.5", seed, self_only_cell): 1.0 for seed in SEEDS
    }
    raw = tmp_path / "task2.txt"
    _write_multitask_raw(raw, 2, overrides)
    task = aggregate_multitask(parse_multitask_file(raw, expected_task=2))
    for target, mask in task["variants"][LOWO]["row_masks"].items():
        for decision in mask["cell_decisions"]:
            assert target not in decision["best_other_witnesses"]
    pi05_decision = next(
        row
        for row in task["variants"][LOWO]["row_masks"]["pi0.5"]["cell_decisions"]
        if row["cell"] == "+12x"
    )
    assert not pi05_decision["certified"]
    smol_decision = next(
        row
        for row in task["variants"][LOWO]["row_masks"]["SmolVLA"]["cell_decisions"]
        if row["cell"] == "+12x"
    )
    assert smol_decision["certified"]
    assert smol_decision["best_other_witnesses"] == ["pi0.5"]


def test_multitask_exit_nonzero_is_rejected_before_success_or_policy_parse(tmp_path):
    raw = tmp_path / "failed.txt"
    raw.write_text(
        "task=1 policy=pi05_libero_ckpt seed=0 dx=0 dy=0 | success=0.500 | exit=0\n"
        "task=1 policy=unknown_failed_ckpt seed=0 dx=0.04 dy=0 | success=garbage | exit=9\n"
    )
    parsed = parse_multitask_file(raw, expected_task=1)
    assert len(parsed.accepted) == 1
    assert len(parsed.rejected) == 1
    assert parsed.rejection_summary()["by_exit_code"] == {"9": 1}


@pytest.mark.skipif(not RESULTS_DIR.is_dir(), reason="needs per-episode results from a run of experiments/states")
def test_production_all_ten_tasks_are_complete_and_outputs_are_deterministic():
    args = (
        default_input_paths(RESULTS_DIR),
        default_multitask_paths(RESULTS_DIR),
    )
    first, payload = generate_artifacts(*args)
    second, _ = generate_artifacts(*args)
    assert {
        name: hashlib.sha256(text.encode()).hexdigest() for name, text in first.items()
    } == {name: hashlib.sha256(text.encode()).hexdigest() for name, text in second.items()}
    assert set(payload["tasks"]) == {str(task_id) for task_id in TASK_IDS}
    assert payload["metadata"]["accepted_rows"]["total"] == 5 * 3 * 6 * 10
    assert all(
        payload["metadata"]["accepted_rows"][f"task{task_id}"] == 5 * 3 * 6
        for task_id in TASK_IDS
    )
    for variant in (VLAJEPA_WITNESS, LOWO):
        assert payload["tasks"]["2"]["headline_inversion"][variant]["survives"]
    ranking = payload["tasks"]["2"]["variants"][VLAJEPA_WITNESS]["ranking"]
    assert [(row["policy"], row["mean"]) for row in ranking[:3]] == [
        ("pi0.5", 0.3625),
        ("SmolVLA+", 0.1375),
        ("pi0", 0.033333),
    ]
    for text in first.values():
        assert payload["metadata"]["input_sha256s"]["mt5_t2_results.txt"] in text
        assert payload["metadata"]["input_sha256s"]["mt5_t9_results.txt"] in text
