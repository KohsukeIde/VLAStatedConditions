from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from common import atomic_write_json
from parse_results import clopper_pearson, parse_results
from toy_fixture import TOY_POINTS, build_toy_episode_list, build_toy_results


def _write_and_parse(tmp_path: Path, manifest: dict, records: list[dict], **kwargs):
    path = tmp_path / "results.json"
    atomic_write_json(path, {"results": records})
    return parse_results(manifest, [path], **kwargs)


def _toy() -> tuple[dict, list[dict]]:
    manifest = build_toy_episode_list()
    return manifest, build_toy_results(manifest)


def test_complete_parse_orders_records_and_reports_parity(tmp_path: Path) -> None:
    manifest, records = _toy()
    shuffled = list(reversed(records))
    result = _write_and_parse(tmp_path, manifest, shuffled)
    assert result["status"] == "COMPLETE"
    assert result["completeness"]["n_expected"] == len(manifest["episodes"])
    assert [record["episode_id"] for record in result["records"]] == [
        episode["episode_id"] for episode in manifest["episodes"]
    ]
    parity = result["parity"]["policies"]
    assert parity["toy_a"]["published_comparison"]["aggregate"]["rate"] == pytest.approx(0.5)
    assert parity["toy_a"]["published_comparison"]["aggregate"]["signed_difference"] == pytest.approx(0.0)
    assert parity["toy_b"]["published_comparison"]["standing"]["rate"] == pytest.approx(1.0)
    assert parity["toy_a"]["counts"] == {
        "n_trials": 6,
        "expected_trials": 6,
        "n_combinations": 1,
        "expected_combinations": 1,
        "episodes_per_combination": 6,
    }
    assert "pass" not in parity["toy_a"]["published_comparison"]["aggregate"]


def test_cell_success_table_counts_successes_per_cell(tmp_path: Path) -> None:
    manifest, records = _toy()
    result = _write_and_parse(tmp_path, manifest, records)
    table = {
        (row["endpoint"], row["policy_id"], row["canonical_cell_id"], row["sim_freq"]): row
        for row in result["cell_success"]
    }
    assert table[("toy_standard", "toy_a", "v0", 501)]["successes"] == 3
    assert table[("toy_standard", "toy_a", "v0", 501)]["trials"] == 6
    assert table[("toy_field", "toy_b", "cell_left", 501)]["successes"] == 0
    assert table[("toy_field", "toy_b", "cell_right", 501)]["rate"] == pytest.approx(1.0)
    assert table[("toy_reference", "toy_reference", "cell_left", 513)]["successes"] == 6


def test_jsonl_and_json_inputs_are_merged(tmp_path: Path) -> None:
    manifest, records = _toy()
    half = len(records) // 2
    jsonl = tmp_path / "results.jsonl"
    jsonl.write_text(
        "".join(json.dumps(record) + "\n" for record in records[:half]),
        encoding="utf-8",
    )
    atomic_write_json(tmp_path / "rest.json", records[half:])
    result = parse_results(manifest, [jsonl, tmp_path / "rest.json"])
    assert result["status"] == "COMPLETE"
    assert result["completeness"]["n_records"] == len(records)


def test_stage_restricted_parse_ignores_other_stages(tmp_path: Path) -> None:
    manifest, records = _toy()
    result = _write_and_parse(
        tmp_path, manifest, records, stage_endpoint="toy_reference"
    )
    assert result["status"] == "COMPLETE"
    assert result["completeness"]["n_expected"] == 36
    assert result["completeness"]["n_ignored_other_stages"] == len(records) - 36
    assert result["parity"] is None


def test_missing_episode_is_incomplete(tmp_path: Path) -> None:
    manifest, records = _toy()
    missing = records.pop()["episode_id"]
    result = _write_and_parse(tmp_path, manifest, records)
    assert result["status"] == "INCOMPLETE"
    assert result["completeness"]["missing_episode_ids"] == [missing]
    assert result["parity"] is None


def test_duplicate_record_is_reported(tmp_path: Path) -> None:
    manifest, records = _toy()
    result = _write_and_parse(tmp_path, manifest, records + [deepcopy(records[0])])
    assert result["status"] == "INCOMPLETE"
    assert result["completeness"]["duplicate_episode_ids"] == [records[0]["episode_id"]]


def test_truncated_json_is_a_parse_failure(tmp_path: Path) -> None:
    manifest, _records = _toy()
    path = tmp_path / "truncated.json"
    path.write_text('{"results":', encoding="utf-8")
    result = parse_results(manifest, [path])
    assert result["status"] == "INCOMPLETE"
    assert result["completeness"]["parse_failures"]


def test_changed_episode_field_and_non_boolean_outcome_are_structural_errors(
    tmp_path: Path,
) -> None:
    manifest, records = _toy()
    records[0]["requested_x_decimal"] = "999"
    records[1]["success"] = 1
    result = _write_and_parse(tmp_path, manifest, records)
    assert result["status"] == "INCOMPLETE"
    errors = "\n".join(item["error"] for item in result["completeness"]["structural_errors"])
    assert "changed/missed episode field 'requested_x_decimal'" in errors
    assert "success must be a JSON boolean" in errors
    assert len(result["completeness"]["missing_episode_ids"]) == 2


def test_record_outside_the_episode_list_is_a_structural_error(tmp_path: Path) -> None:
    manifest, records = _toy()
    stray = deepcopy(records[0])
    stray["episode_id"] = "f" * 64
    result = _write_and_parse(tmp_path, manifest, records + [stray])
    assert result["status"] == "INCOMPLETE"
    assert any(
        "outside the episode list" in item["error"]
        for item in result["completeness"]["structural_errors"]
    )


def test_clopper_pearson_matches_known_interval() -> None:
    lower, upper = clopper_pearson(55, 300)
    assert lower == pytest.approx(0.14120072116427718, abs=2e-15)
    assert upper == pytest.approx(0.2318464686087358, abs=2e-15)
    assert clopper_pearson(0, 10)[0] == 0.0
    assert clopper_pearson(10, 10)[1] == 1.0
    assert len(TOY_POINTS) == 6
