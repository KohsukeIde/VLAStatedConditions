from __future__ import annotations

import numpy as np
import pytest

from analyze import (
    influence_diagnostics,
    leave_one_policy_diagnostics,
    lopo_peer_masks,
)
from toy_fixture import build_toy_episode_list, build_toy_results


def _lopo_record(
    *,
    endpoint: str,
    policy: str,
    cell: str,
    urdf: str,
    point: str,
    success: bool,
) -> dict:
    return {
        "endpoint": endpoint,
        "orientation": "upright",
        "policy_id": policy,
        "policy_rng_seed": 0,
        "canonical_cell_id": cell,
        "urdf_id": urdf,
        "base_point_id": point,
        "success": success,
    }


@pytest.mark.parametrize(
    ("peer_successes", "peer_reaches"),
    [(5, True), (4, False)],
)
def test_lopo_uses_literal_five_of_six_boundary(
    peer_successes: int,
    peer_reaches: bool,
) -> None:
    policy_ids = ["p0", "p1", "peer"]
    urdfs = ["u0", "u1"]
    points = [f"q{i}" for i in range(6)]
    spec = {
        "policy_ids": policy_ids,
        "urdf_ids": urdfs,
        "policy_rng_seeds": {policy: [0] for policy in policy_ids},
        "field_endpoint": "field",
        "standard_endpoint": "standard",
        "standing_orientation": "upright",
        "b0_point_ids": points,
    }
    records = []
    for policy in policy_ids:
        for urdf in urdfs:
            for point in points:
                records.append(
                    _lopo_record(
                        endpoint="field",
                        policy=policy,
                        cell="cell",
                        urdf=urdf,
                        point=point,
                        # The evaluated pair both fail; only the held-out peer
                        # may reach the literal >=5/6 rule on every URDF.
                        success=(
                            policy == "peer"
                            and int(point.removeprefix("q")) < peer_successes
                        ),
                    )
                )
        for point in points:
            records.append(
                _lopo_record(
                    endpoint="standard",
                    policy=policy,
                    cell="v0",
                    urdf="u0",
                    point=point,
                    success=(
                        policy == "peer"
                        and int(point.removeprefix("q")) < peer_successes
                    ),
                )
            )
    masks = lopo_peer_masks(records, spec, ["cell"])
    pair = masks["p0__vs__p1"]
    assert pair["peer_policies"] == ["peer"]
    assert pair["LOPO_reached_cell_ids"] == (
        ["cell"] if peer_reaches else []
    )
    # For p0 vs peer the only outside policy is p1, which fails; neither member
    # of the pair is allowed to rescue its own mask.
    assert masks["p0__vs__peer"]["LOPO_reached_cell_ids"] == []


def test_leave_cell_and_unique_position_diagnostics() -> None:
    manifest = build_toy_episode_list()
    records = build_toy_results(manifest)
    spec = manifest["analysis_spec"]
    standard = np.asarray([0.5, 1.0])
    b0 = standard.copy()
    real = np.asarray([0.5, 1.0])
    result = influence_diagnostics(
        records=records,
        spec=spec,
        mask_cells=["cell_left", "cell_right"],
        standard_exact=standard,
        b0_exact=b0,
        real_point=real,
    )
    assert set(result["leave_one_cell_out"]) == {"cell_left", "cell_right"}
    assert all(
        row["defined"] for row in result["leave_one_cell_out"].values()
    )
    assert len(result["leave_one_unique_position_out"]) == 12
    assert all(
        "field_vs_standard" in row
        for row in result["leave_one_unique_position_out"].values()
        if row["defined"]
    )
    left_omitted = result["leave_one_cell_out"]["cell_left"][
        "field_vs_standard"
    ]
    assert left_omitted["Delta_M_gt"] == pytest.approx(-0.25)
    assert left_omitted["Delta_M_lt"] == pytest.approx(-0.25)
    assert left_omitted["Delta_tau"] is None
    right_omitted = result["leave_one_cell_out"]["cell_right"][
        "field_vs_standard"
    ]
    assert right_omitted == pytest.approx(
        {
            "Delta_M_gt": -0.5,
            "Delta_M_lt": -0.5,
            "Delta_tau": -2.0,
        }
    )
    one_position = result["leave_one_unique_position_out"]["x=10,y=0"][
        "field_vs_standard"
    ]
    assert one_position == pytest.approx(
        {
            "Delta_M_gt": -0.5,
            "Delta_M_lt": -0.5,
            "Delta_tau": -2.0,
        }
    )


def test_leave_one_policy_reports_literal_numeric_influence() -> None:
    policy_ids = ["a", "b", "c", "d"]
    standard = np.asarray([0.1, 0.2, 0.3, 0.4])
    field = np.asarray([0.4, 0.3, 0.2, 0.1])
    real = field.copy()
    repeated = lambda values: np.repeat(values[None, :], 3, axis=0)
    full_positive = {
        "point": {
            "M_gt": {"delta": 1.0},
            "M_lt": {"delta": 1.0},
        },
        "g_tau": 2.0,
    }
    result = leave_one_policy_diagnostics(
        policy_ids=policy_ids,
        standard_exact=standard,
        b0_exact=standard,
        field_exact=field,
        standard_bootstrap=repeated(standard),
        b0_bootstrap=repeated(standard),
        field_bootstrap=repeated(field),
        real_draws=repeated(real),
        real_point=real,
        real_mean=real,
        full_comparison_std=full_positive,
        full_comparison_b0=full_positive,
    )
    # Removing an endpoint policy leaves reversal MMRV 1/6; removing either
    # middle policy leaves 4/15.  The remaining rankings are full reversals,
    # so the Kendall improvement is exactly 2 in every case.
    expected_m = {"a": 1 / 6, "b": 4 / 15, "c": 4 / 15, "d": 1 / 6}
    for omitted, expected in expected_m.items():
        row = result["results"][omitted]
        for comparison_name in ("field_vs_standard", "field_vs_B0"):
            comparison = row[comparison_name]
            assert comparison["point"]["M_gt"]["delta"] == pytest.approx(
                expected
            )
            assert comparison["point"]["M_lt"]["delta"] == pytest.approx(
                expected
            )
            assert comparison["g_tau"] == pytest.approx(2.0)
        assert row["sign_change_or_zero_vs_full"] is False
    assert result["roster_sensitive"] is False
