from __future__ import annotations

from collections import Counter, defaultdict

from common import MANIFEST_KEY_FIELDS, physical_state_id
from episodes import (
    EPISODE_LIST_PATH,
    STAGES,
    build_episode_list,
    episodes_for_stage,
    load_episode_list,
)
from run_episodes import URDF_VERSION_BY_ID


def _manifest():
    return load_episode_list(EPISODE_LIST_PATH)


def test_shipped_episode_list_equals_regeneration() -> None:
    assert build_episode_list() == _manifest()


def test_episode_counts_and_analysis_spec() -> None:
    manifest = _manifest()
    episodes = manifest["episodes"]
    counts = Counter(row["endpoint"] for row in episodes)
    assert counts == {
        "m1_prime": 2100,
        "stage1_reference": 432,
        "field": 1344,
    }
    assert len(episodes) == 3876
    endpoint_runs = [
        endpoint
        for index, endpoint in enumerate(row["endpoint"] for row in episodes)
        if index == 0 or endpoint != episodes[index - 1]["endpoint"]
    ]
    assert endpoint_runs == ["m1_prime", "stage1_reference", "field"]
    assert sum(
        row["endpoint"] == "m1_prime" and row["orientation"] == "upright"
        for row in episodes
    ) == 700
    spec = manifest["analysis_spec"]
    assert spec["n_replicates"] == 100_000
    assert spec["beta_draw_seed"] == 20260722
    assert spec["bootstrap_seed"] == 20260723
    assert spec["simultaneous_interval_family_size"] == 20
    assert len(spec["official_point_ids"]) == 25
    assert len(spec["b0_point_ids"]) == 6
    assert len(spec["primary_cell_ids"]) == 5
    assert len(spec["interstitial_cell_ids"]) == 3
    assert all(trials == 25 for _successes, trials in spec["real_counts"].values())


def test_stage_names_select_the_endpoints() -> None:
    manifest = _manifest()
    assert set(STAGES) == {"parity", "reference", "field"}
    assert len(episodes_for_stage(manifest["episodes"], "parity")) == 2100
    assert len(episodes_for_stage(manifest["episodes"], "reference")) == 432
    assert len(episodes_for_stage(manifest["episodes"], "field")) == 1344
    assert len(episodes_for_stage(manifest["episodes"], "all")) == 3876


def test_episode_keys_are_unique_and_physical_hash_is_full_sha256() -> None:
    manifest = _manifest()
    episodes = manifest["episodes"]
    keys = [tuple(row[field] for field in MANIFEST_KEY_FIELDS) for row in episodes]
    assert len(keys) == len(set(keys))
    assert len({row["episode_id"] for row in episodes}) == len(episodes)
    for row in episodes:
        assert len(row["physical_state_id"]) == 64
        assert row["physical_state_id"] == physical_state_id(row)


def test_primary_duplicate_structure_and_reset_sharing_every_stratum() -> None:
    manifest = _manifest()
    primary = set(manifest["analysis_spec"]["primary_cell_ids"])
    strata: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for row in manifest["episodes"]:
        if row["endpoint"] == "field" and row["canonical_cell_id"] in primary:
            strata[
                (row["policy_id"], row["policy_rng_seed"], row["urdf_id"])
            ].append(row)
    assert len(strata) == 28
    for rows in strata.values():
        assert len(rows) == 30
        xy = Counter(
            (row["requested_x_decimal"], row["requested_y_decimal"])
            for row in rows
        )
        states = Counter(row["physical_state_id"] for row in rows)
        assert len(xy) == len(states) == 22
        assert Counter(xy.values()) == Counter({1: 14, 2: 8})
        assert sorted(xy.values()) == sorted(states.values())
        for coordinate, appearances in xy.items():
            if appearances == 2:
                duplicate_rows = [
                    row
                    for row in rows
                    if (
                        row["requested_x_decimal"],
                        row["requested_y_decimal"],
                    )
                    == coordinate
                ]
                assert len({row["env_reset_seed"] for row in duplicate_rows}) == 1
                assert len({row["physical_state_id"] for row in duplicate_rows}) == 1


def test_reset_seed_is_policy_independent_for_same_physical_request() -> None:
    manifest = _manifest()
    grouped: dict[tuple[str, str, str, str], set[int]] = defaultdict(set)
    for row in manifest["episodes"]:
        grouped[
            (
                row["requested_x_decimal"],
                row["requested_y_decimal"],
                row["orientation"],
                row["urdf_id"],
            )
        ].add(row["env_reset_seed"])
    assert grouped
    assert all(len(values) == 1 for values in grouped.values())


def test_policy_configs_and_octo_seed_roster() -> None:
    manifest = _manifest()
    spec = manifest["analysis_spec"]
    assert spec["policy_rng_seeds"]["octo_base"] == [0, 2, 4]
    for policy_id in spec["rt1_policy_ids"]:
        assert spec["policy_rng_seeds"][policy_id] == [0]
    for row in manifest["episodes"]:
        assert row["control_freq"] == 3
        assert row["max_episode_steps"] == 80
        if row["policy_id"] == spec["reference_policy_id"]:
            assert row["sim_freq"] in [501, 513]
        else:
            expected = (
                513 if row["policy_id"] in spec["rt1_policy_ids"] else 501
            )
            assert row["sim_freq"] == expected
    reference = [
        row for row in manifest["episodes"]
        if row["endpoint"] == "stage1_reference"
    ]
    assert Counter(row["sim_freq"] for row in reference) == {
        501: 216,
        513: 216,
    }
    paired: dict[tuple, list[dict]] = defaultdict(list)
    for row in reference:
        paired[
            (
                row["canonical_cell_id"],
                row["base_point_id"],
                row["urdf_id"],
                row["orientation"],
            )
        ].append(row)
    assert all({row["sim_freq"] for row in rows} == {501, 513} for rows in paired.values())
    assert all(len({row["env_reset_seed"] for row in rows}) == 1 for rows in paired.values())
    assert all(len({row["physical_state_id"] for row in rows}) == 1 for rows in paired.values())


def test_serialized_urdf_ids_map_to_official_runtime_names() -> None:
    manifest = _manifest()
    assert manifest["serialized_orders"]["urdf_ids"] == [
        "None",
        "recolor_tabletop_1",
        "recolor_tabletop_2",
        "recolor_cabinet_1",
    ]
    assert URDF_VERSION_BY_ID == {
        "None": "",
        "recolor_tabletop_1": "recolor_tabletop_visual_matching_1",
        "recolor_tabletop_2": "recolor_tabletop_visual_matching_2",
        "recolor_cabinet_1": "recolor_cabinet_visual_matching_1",
    }
