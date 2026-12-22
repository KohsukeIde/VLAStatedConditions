from __future__ import annotations

import numpy as np
import pytest

from analyze import simultaneous_intervals
from common import ContractError


def test_max_abs_centered_familywise_radius_is_literal_95pct_higher() -> None:
    result = simultaneous_intervals(
        policy_ids=["a", "b"],
        standard_exact=np.asarray([0.0, 0.0]),
        field_exact=np.asarray([0.0, 0.0]),
        b0_exact=np.asarray([0.0, 0.0]),
        # Centered max errors are exactly [0,.1,.2,.3,.4].  The frozen
        # method="higher" result is .4, whereas linear interpolation is .38.
        standard_bootstrap=np.asarray(
            [[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [0.4, 0.0]]
        ),
        field_bootstrap=np.zeros((5, 2)),
        b0_bootstrap=np.zeros((5, 2)),
        declared_family_size=2,
    )
    assert result["family_size"] == 2
    assert np.quantile(
        [0.0, 0.1, 0.2, 0.3, 0.4],
        0.95,
        method="linear",
    ) == pytest.approx(
        0.38
    )
    assert result["critical_radius"] == pytest.approx(0.4)
    row = result["rows"][0]
    assert row["standard"]["familywise_95"] == pytest.approx([-0.4, 0.4])
    assert row["field"]["familywise_95"] == pytest.approx([-0.4, 0.4])
    assert row["B0_descriptive"]["rowwise_centered_95"] == pytest.approx([0.0, 0.0])


def test_simultaneous_interval_family_size_must_match_2_times_pairs() -> None:
    with pytest.raises(ContractError, match="simultaneous family"):
        simultaneous_intervals(
            policy_ids=["a", "b", "c"],
            standard_exact=np.zeros(3),
            field_exact=np.zeros(3),
            b0_exact=np.zeros(3),
            standard_bootstrap=np.zeros((2, 3)),
            field_bootstrap=np.zeros((2, 3)),
            b0_bootstrap=np.zeros((2, 3)),
            declared_family_size=20,
        )


def test_five_policy_family_contains_ten_pairs_and_twenty_contrasts() -> None:
    exact = np.linspace(0.1, 0.5, 5)
    draws = np.repeat(exact[None, :], 3, axis=0)
    result = simultaneous_intervals(
        policy_ids=["a", "b", "c", "d", "e"],
        standard_exact=exact,
        field_exact=exact,
        b0_exact=exact,
        standard_bootstrap=draws,
        field_bootstrap=draws,
        b0_bootstrap=draws,
        declared_family_size=20,
    )
    assert result["family_size"] == 20
    assert len(result["rows"]) == 10
    assert result["rows"][0]["pair"] == "a__minus__b"
    assert result["rows"][0]["standard"]["point"] == pytest.approx(-0.1)
