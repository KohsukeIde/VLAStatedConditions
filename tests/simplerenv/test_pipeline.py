"""parse -> select -> analyze on the synthetic fixture, as functions and as CLIs."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

import analyze as analyze_cli
import parse_results as parse_cli
import select_conditions as select_cli
from analyze import analyze
from common import atomic_write_json
from parse_results import parse_results
from select_conditions import select_reference_cells
from toy_fixture import build_toy_episode_list, build_toy_results


def _run_pipeline(tmp_path: Path) -> tuple[dict, dict, dict]:
    manifest = build_toy_episode_list()
    results_path = tmp_path / "results.json"
    atomic_write_json(results_path, {"results": build_toy_results(manifest)})
    parsed = parse_results(manifest, [results_path])
    assert parsed["status"] == "COMPLETE"
    selection = select_reference_cells(parsed["records"], manifest["analysis_spec"])
    result = analyze(manifest, parsed["records"], selection)
    return parsed, selection, result


def test_pipeline_reproduces_hand_computed_statistics(tmp_path: Path) -> None:
    parsed, selection, result = _run_pipeline(tmp_path)
    assert selection["reached_primary_cell_ids"] == ["cell_left", "cell_right"]
    tables = result["endpoint_tables"]
    # toy_a: 3/6 standard, all field placements; toy_b: 6/6 standard, only cell_right.
    assert tables["toy_a"]["S_std"] == pytest.approx(0.5)
    assert tables["toy_b"]["S_std"] == pytest.approx(1.0)
    assert tables["toy_a"]["S_field_mask"] == pytest.approx(1.0)
    assert tables["toy_b"]["S_field_mask"] == pytest.approx(0.5)
    assert tables["toy_a"]["n"] == {"S_std": 6, "S_B0": 6, "S_field_mask": 12, "S_field_all5": 12}
    point = result["analysis"]["primary"]["field_vs_standard"]["point"]
    # Real k/N is 0.5 and 1.0: the standard ordering agrees (tau 1, MMRV 0),
    # the reference-selected ordering is reversed (tau -1, MMRV 0.5).
    assert point["tau_baseline"] == pytest.approx(1.0)
    assert point["tau_field"] == pytest.approx(-1.0)
    assert point["Delta_tau"] == pytest.approx(-2.0)
    for relation in ("gt", "lt"):
        assert point[f"M_{relation}"]["baseline"]["value"] == pytest.approx(0.0)
        assert point[f"M_{relation}"]["field"]["value"] == pytest.approx(0.5)
        assert point[f"M_{relation}"]["delta"] == pytest.approx(-0.5)
    assert result["analysis"]["real_observed_k_over_N"] == {"toy_a": 0.5, "toy_b": 1.0}
    assert result["analysis"]["seeds"] == {"beta": 20260722, "bootstrap": 20260723, "replicates": 256}
    summary = result["analysis"]["primary"]["field_vs_standard"]["R_only"]["Delta_M_gt"]["summary"]
    assert summary["q025"] <= summary["q500"] <= summary["q975"]
    assert result["n_episodes"] == len(parsed["records"])
    assert set(result["analysis"]) >= {
        "primary", "simultaneous_contrasts", "leave_one_policy_out",
        "leave_one_cell_out", "leave_one_unique_position_out", "deduplicated_sensitivity",
    }
    for key in ("verdict", "budget", "GO_A", "GO_B", "GO_C"):
        assert key not in result and key not in result["analysis"]


def test_pipeline_is_deterministic(tmp_path: Path) -> None:
    first = _run_pipeline(tmp_path / "a")[2]
    second = _run_pipeline(tmp_path / "b")[2]
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_analysis_needs_a_reference_selected_cell(tmp_path: Path) -> None:
    manifest = build_toy_episode_list()
    records = build_toy_results(manifest)
    for record in records:
        if record["endpoint"] == "toy_reference" and record["canonical_cell_id"] != "v0":
            record["success"] = False
    selection = select_reference_cells(records, manifest["analysis_spec"])
    assert selection["reached_primary_cell_ids"] == []
    with pytest.raises(Exception, match="no extrapolative cell is reference-selected"):
        analyze(manifest, records, selection)


def test_command_line_pipeline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = build_toy_episode_list()
    episodes_path = tmp_path / "episodes.json.gz"
    with gzip.open(episodes_path, "wt", encoding="utf-8") as handle:
        json.dump(manifest, handle)
    results_path = tmp_path / "results.jsonl"
    results_path.write_text(
        "".join(json.dumps(record) + "\n" for record in build_toy_results(manifest)),
        encoding="utf-8",
    )
    parsed_path = tmp_path / "parsed.json"
    selection_path = tmp_path / "selection.json"
    analysis_path = tmp_path / "analysis.json"
    assert parse_cli.main([
        "--episodes", str(episodes_path), "--result", str(results_path),
        "--output", str(parsed_path),
    ]) == 0
    assert "PARSE_STATUS status=COMPLETE records=72/72" in capsys.readouterr().out
    assert select_cli.main([
        "--episodes", str(episodes_path), "--parsed", str(parsed_path),
        "--output", str(selection_path),
    ]) == 0
    assert "REFERENCE_SELECTED extrapolative=cell_left,cell_right" in capsys.readouterr().out
    assert analyze_cli.main([
        "--episodes", str(episodes_path), "--parsed", str(parsed_path),
        "--selection", str(selection_path), "--output", str(analysis_path),
    ]) == 0
    out = capsys.readouterr().out
    assert "Kendall tau-b vs real: standard 1.0000, reference-selected -1.0000" in out
    assert "MMRV (gt) vs real: standard 0.0000, reference-selected 0.5000" in out
    assert json.loads(analysis_path.read_text())["reference_selected_cells"] == ["cell_left", "cell_right"]
