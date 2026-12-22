#!/usr/bin/env python3
"""Light, offline tests for the field-geometry generator."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path

_REFERENCE_DIR = (
    Path(__file__).resolve().parents[3]
    / "experiments" / "simplerenv_real_robot" / "reference"
)
sys.path.insert(0, str(_REFERENCE_DIR))
import build_field_geometry as geometry
import validate_field_geometry as validator


class FieldGeometryTests(unittest.TestCase):
    def test_pairing_is_preserved_under_rigid_shift(self) -> None:
        shift = (0.0790625, -0.0275)
        shifted = geometry.shifted_points(shift)
        self.assertEqual(len(shifted), 6)
        for base, requested in zip(geometry.BASE_POINTS, shifted):
            self.assertAlmostEqual(requested[0] - base[0], shift[0], places=12)
            self.assertAlmostEqual(requested[1] - base[1], shift[1], places=12)
        for first, second in product(range(6), repeat=2):
            base_delta = (
                geometry.BASE_POINTS[first][0] - geometry.BASE_POINTS[second][0],
                geometry.BASE_POINTS[first][1] - geometry.BASE_POINTS[second][1],
            )
            shifted_delta = (
                shifted[first][0] - shifted[second][0],
                shifted[first][1] - shifted[second][1],
            )
            self.assertAlmostEqual(base_delta[0], shifted_delta[0], places=12)
            self.assertAlmostEqual(base_delta[1], shifted_delta[1], places=12)

    def test_hand_computed_classifications_and_taint(self) -> None:
        extrapolative = geometry.shifted_points((0.07, 0.0))
        self.assertEqual(
            geometry.classify_points(extrapolative),
            ("extrapolative", False, None),
        )

        # A pure half-row shift preserves the six-point pairing, stays in-hull,
        # and places every point exactly 0.5 normalized units off-grid.
        interstitial = geometry.shifted_points((0.0, geometry.DY / 2))
        self.assertEqual(
            geometry.classify_points(interstitial),
            ("interstitial", False, None),
        )
        self.assertTrue(
            all(
                math.isclose(
                    geometry.distance_to_official_grid(point), 0.5, abs_tol=1e-12
                )
                for point in interstitial
            )
        )

        mixed = geometry.shifted_points((geometry.DX / 2, 0.0))
        mixed_class, rejected, reason = geometry.classify_points(mixed)
        self.assertEqual(mixed_class, "mixed")
        self.assertTrue(rejected)
        self.assertEqual(reason, "inside_outside_mixture")

        near_tuning_positions = geometry.shifted_points((0.0646875, 0.0))
        tainted, reasons, clearance = geometry.taint_status(
            (0.0646875, 0.0), near_tuning_positions
        )
        self.assertTrue(tainted)
        self.assertIn("shifted_point_within_taint_radius", reasons)
        self.assertLess(clearance, geometry.TAINT_RADIUS_NORMALIZED)

    def test_distance_field_matches_hand_computation(self) -> None:
        point = (
            (geometry.OFFICIAL_X[0] + geometry.OFFICIAL_X[1]) / 2,
            (geometry.OFFICIAL_Y[0] + geometry.OFFICIAL_Y[1]) / 2,
        )
        self.assertAlmostEqual(
            geometry.distance_to_official_grid(point), math.sqrt(0.5), places=12
        )

    def test_default_inventory_and_determinism(self) -> None:
        payload = geometry.generate_payload()
        self.assertEqual(payload["summary"]["n_untainted_extrapolative"], 9)
        self.assertEqual(payload["summary"]["n_untainted_interstitial"], 4)
        self.assertEqual(
            [cell["validation_rank"] for cell in payload["ranked_validation_cells"]],
            list(range(1, 14)),
        )
        self.assertEqual(
            payload["config"]["base_subgrid"]["official_row_indices"], [1, 2, 3]
        )
        self.assertEqual(payload["config"]["lattice"]["spacing_divisors_xy"], [8, 2])

        untainted_extrapolative_by_y = {
            shift_y: sum(
                cell["class"] == "extrapolative"
                and not cell["tainted"]
                and cell["shift_vector_xy_m"][1] == shift_y
                for cell in payload["cells"]
            )
            for shift_y in (-0.11, -0.055, 0.0, 0.055, 0.11)
        }
        self.assertEqual(
            untainted_extrapolative_by_y,
            {-0.11: 1, -0.055: 3, 0.0: 1, 0.055: 3, 0.11: 1},
        )
        interstitial_shifts = {
            tuple(cell["shift_vector_xy_m"])
            for cell in payload["cells"]
            if cell["class"] == "interstitial" and not cell["tainted"]
        }
        self.assertEqual(
            interstitial_shifts,
            {
                (-0.0071875, -0.055),
                (-0.0071875, 0.055),
                (0.0, -0.055),
                (0.0, 0.055),
            },
        )

        top_eight = payload["ranked_validation_cells"][:8]
        extrapolative_y_bands = {
            geometry.y_shift_sign_band(cell["shift_vector_xy_m"])
            for cell in top_eight
            if cell["class"] == "extrapolative"
        }
        self.assertEqual(extrapolative_y_bands, {"negative", "zero", "positive"})
        self.assertTrue(any(cell["class"] == "interstitial" for cell in top_eight))

        # The explicit candidate-window rule must also hold on a finer y lattice;
        # it is not an accident of the dy/2 default.
        for candidate_payload in (payload, geometry.generate_payload(lattice_divisor_y=8)):
            all_cells = (
                candidate_payload["cells"] + candidate_payload["rejected_cells"]
            )
            self.assertTrue(all_cells)
            for cell in all_cells:
                shifted_y = [point["requested_xy_m"][1] for point in cell["points"]]
                self.assertGreaterEqual(min(shifted_y), geometry.FRUSTUM_Y_WINDOW[0])
                self.assertLessEqual(max(shifted_y), geometry.FRUSTUM_Y_WINDOW[1])

        script = _REFERENCE_DIR / "build_field_geometry.py"
        with tempfile.TemporaryDirectory() as temporary_directory:
            first = Path(temporary_directory) / "first.json"
            second = Path(temporary_directory) / "second.json"
            for output in (first, second):
                subprocess.run(
                    [sys.executable, str(script), "--output", str(output)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_validator_rejects_hand_edited_candidate_metadata(self) -> None:
        payload = geometry.generate_payload()
        with tempfile.TemporaryDirectory() as temporary_directory:
            canonical = Path(temporary_directory) / "canonical.json"
            geometry.atomic_write_json(canonical, payload)
            loaded, selected, digest = validator.load_ranked_candidates(canonical, 8)
            self.assertEqual(loaded, payload)
            self.assertEqual(len(selected), 8)
            self.assertEqual(len(digest), 64)

            tampered = json.loads(canonical.read_text(encoding="utf-8"))
            tampered["ranked_validation_cells"][0]["tainted"] = True
            tampered_path = Path(temporary_directory) / "tampered.json"
            tampered_path.write_text(
                json.dumps(tampered, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "deterministic regeneration"):
                validator.load_ranked_candidates(tampered_path, 8)


if __name__ == "__main__":
    unittest.main()
