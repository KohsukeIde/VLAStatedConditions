import hashlib
from pathlib import Path

import numpy as np
import pytest

from certification_data import CANONICAL_CELLS, SEEDS, default_input_paths
from make_multitask_sensitivity import (
    LOWO,
    OUTPUT_NAMES,
    PRIMARY_WITNESS,
    certified_field_metric,
    generate_artifacts,
    inversion_verdict,
    paired_field_contrast,
)
from make_multitask_certification_table import TASK_IDS, default_multitask_paths


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def _production_args():
    if not RESULTS_DIR.is_dir():
        pytest.skip("needs per-episode results from a run of experiments/states")
    return (
        default_input_paths(RESULTS_DIR),
        default_multitask_paths(RESULTS_DIR),
    )


def _by_id(payload, contrast_id):
    return next(row for row in payload["contrasts"] if row["id"] == contrast_id)


def test_empty_certified_mask_is_undefined_not_zero():
    matrix = np.ones((len(SEEDS), len(CANONICAL_CELLS)), dtype=float)
    metric = certified_field_metric(matrix, ())
    contrast = paired_field_contrast(matrix, matrix, ())

    assert metric["defined"] is False
    assert metric["mean"] is None
    assert metric["per_seed"] == [None, None, None]
    assert metric["cells"] == 0
    assert contrast["defined"] is False
    assert contrast["point_estimate"] is None
    assert contrast["ci_95"] is None
    assert contrast["excludes_zero"] is None


def test_production_tau_sensitivity_is_deterministic_sha_embedded_and_rejects_failures():
    first, tau_payload, _ = generate_artifacts(*_production_args())
    second, _, _ = generate_artifacts(*_production_args())

    assert set(first) == set(OUTPUT_NAMES)
    assert {
        name: hashlib.sha256(text.encode()).hexdigest() for name, text in first.items()
    } == {name: hashlib.sha256(text.encode()).hexdigest() for name, text in second.items()}
    for digest in tau_payload["metadata"]["input_sha256s"].values():
        assert all(digest in text for text in first.values())

    assert tau_payload["metadata"]["accepted_rows"]["total"] == 5 * 3 * 6 * 10
    assert set(tau_payload["records"]["0.75"]["tasks"]) == {
        str(task_id) for task_id in TASK_IDS
    }
    assert tau_payload["metadata"]["rejected_rows"]["task0"]["total"] == 54
    assert tau_payload["metadata"]["rejected_rows"]["task0"]["by_exit_code"] == {
        "1": 54
    }

    task1_lowo_vlajepa = tau_payload["records"]["0.75"]["tasks"]["1"][
        "variants"
    ][LOWO]["certified_fields"]["VLA-JEPA"]
    assert task1_lowo_vlajepa["mean"] is None
    assert task1_lowo_vlajepa["cells"] == 0

    task2_tau09_mask = tau_payload["records"]["0.90"]["tasks"]["2"][
        "variants"
    ][PRIMARY_WITNESS]["mask"]
    assert [row["cell"] for row in task2_tau09_mask["certified_cells"]] == [
        "+4x",
        "-8y",
    ]

    for tau in ("0.50", "0.75", "0.90"):
        for variant in (PRIMARY_WITNESS, LOWO):
            assert tau_payload["records"][tau]["claims"][variant][
                "task2_ordering_inversion"
            ]["survives"] is True
        assert tau_payload["records"][tau]["claims"][PRIMARY_WITNESS][
            "compression_pairs"
        ]["all_survive"] is True
    assert tau_payload["records"]["0.50"]["claims"][LOWO]["compression_pairs"][
        "all_survive"
    ] is True
    for tau in ("0.75", "0.90"):
        assert tau_payload["records"][tau]["claims"][LOWO]["compression_pairs"][
            "all_survive"
        ] is None


def test_production_contrasts_reproduce_registered_intervals_and_exclusions():
    artifacts, _, payload = generate_artifacts(*_production_args())

    smol = _by_id(payload, "task2_pi05_minus_smolvla")
    assert smol["certified_field"]["point_estimate"] == 0.354167
    assert smol["certified_field"]["ci_95"] == [0.1, 0.6625]
    assert smol["certified_field"]["excludes_zero"] is True
    assert smol["bench"]["point_estimate"] == 0.0
    assert smol["bench"]["ci_95"] == [-0.1, 0.1]
    assert smol["bench"]["excludes_zero"] is False
    assert "+0.354 | [+0.100, +0.663]" in artifacts["field_contrast_intervals.md"]

    smol_plus = _by_id(payload, "task2_pi05_minus_smolvlap")
    assert smol_plus["certified_field"]["point_estimate"] == 0.225
    assert smol_plus["certified_field"]["ci_95"] == [-0.016667, 0.483333]
    assert smol_plus["certified_field"]["excludes_zero"] is False
    assert smol_plus["bench"]["point_estimate"] == -0.116667
    assert smol_plus["bench"]["ci_95"] == [-0.15, -0.1]
    assert smol_plus["bench"]["excludes_zero"] is True

    exclusions = {
        (row["contrast_id"], row["metric"])
        for row in payload["exclusion_summary"]["excludes_zero"]
    }
    assert exclusions == {
        ("task0_pi05_minus_smolvla", "certified_field"),
        ("task1_vlajepa_minus_pi05", "certified_field"),
        ("task2_pi05_minus_pi0", "certified_field"),
        ("task2_pi05_minus_pi0", "bench"),
        ("task2_pi05_minus_smolvlap", "bench"),
        ("task2_pi05_minus_smolvla", "certified_field"),
        ("task9_smolvla_minus_pi05", "certified_field"),
        ("task9_smolvlap_minus_pi05", "bench"),
        ("task9_smolvlap_minus_pi05", "certified_field"),
    }

    verdicts = {row["id"]: row for row in payload["inversion_summary"]}
    assert verdicts["task4_smolvlap_minus_smolvla"]["significance"] == "directional"
    assert verdicts["task6_smolvlap_minus_pi05"]["significance"] == "directional"
    assert verdicts["task9_smolvla_minus_pi05"]["significance"] == "one-side"
    assert verdicts["task9_smolvlap_minus_pi05"]["significance"] == "both-sides"
    fragment = artifacts["inversion_summary_cell_enumeration.tex"]
    assert "Task & Inverted pair" in fragment
    # The cell-enumeration fragment is not the manuscript's: it must announce
    # that on its first line, and the old name must not be emitted at all.
    assert fragment.splitlines()[0].startswith("% SUPERSEDED for the manuscript by inversion_summary_<date>.tex")
    assert "inversion_summary.tex" not in artifacts


def test_inversion_verdict_covers_both_one_directional_and_none_branches():
    def metric(point, excludes):
        return {"point_estimate": point, "excludes_zero": excludes}

    assert inversion_verdict(metric(0.2, True), metric(-0.3, True))["significance"] == "both-sides"
    assert inversion_verdict(metric(0.2, True), metric(-0.3, False))["significance"] == "one-side"
    assert inversion_verdict(metric(0.2, False), metric(-0.3, False))["significance"] == "directional"
    assert inversion_verdict(metric(0.2, True), metric(0.3, True))["significance"] == "none"
