from __future__ import annotations

from typing import Any

import run_episodes as runner
from episodes import EPISODE_LIST_PATH, load_episode_list


class FakeOctoInference:
    def __init__(
        self,
        *,
        model: object,
        policy_setup: str,
        init_rng: int,
        action_scale: float,
    ) -> None:
        self.model = model
        self.policy_setup = policy_setup
        self.init_rng = init_rng
        self.action_scale = action_scale


def _octo_episodes() -> list[dict[str, Any]]:
    manifest = load_episode_list(EPISODE_LIST_PATH)
    return [
        episode
        for episode in manifest["episodes"]
        if episode["policy_id"] == "octo_base"
    ]


def _key_map(episodes: list[dict[str, Any]]) -> dict[str, int]:
    return {
        episode["episode_id"]: runner.octo_episode_rng_key(
            episode["policy_rng_seed"], episode["episode_id"]
        )
        for episode in episodes
    }


def _wired_key_map(episodes: list[dict[str, Any]]) -> dict[str, int]:
    policy = {
        "kind": "octo",
        "octo_class": FakeOctoInference,
        "loaded_model": object(),
    }
    return {
        episode["episode_id"]: runner._episode_model(
            policy, episode
        ).init_rng
        for episode in episodes
    }


def test_octo_episode_rng_key_has_a_canonical_pure_known_answer() -> None:
    episode_id = "0" * 64
    expected = 1825732795

    assert runner.octo_episode_rng_key(2, episode_id) == expected
    for other_id in ("1" * 64, "f" * 64, "2" * 64):
        runner.octo_episode_rng_key(2, other_id)
    assert runner.octo_episode_rng_key(2, episode_id) == expected
    assert runner.octo_episode_rng_key(0, episode_id) != expected


def test_all_distinct_octo_episodes_have_distinct_keys_within_each_stratum() -> None:
    episodes = _octo_episodes()
    assert {episode["policy_rng_seed"] for episode in episodes} == {0, 2, 4}

    for stratum_seed in (0, 2, 4):
        stratum = [
            episode
            for episode in episodes
            if episode["policy_rng_seed"] == stratum_seed
        ]
        keys = list(_key_map(stratum).values())
        assert len(keys) == len(stratum)
        assert len(set(keys)) == len(keys)


def test_octo_keys_are_invariant_to_slice_boundaries_and_execution_order() -> None:
    episodes = [
        episode
        for episode in _octo_episodes()
        if episode["policy_rng_seed"] == 2
    ]
    expected = _wired_key_map(episodes)

    boundaries = (0, 1, 17, len(episodes) // 2, len(episodes) - 1, len(episodes))
    sliced: dict[str, int] = {}
    for start, end in zip(boundaries, boundaries[1:]):
        sliced.update(_wired_key_map(episodes[start:end]))

    assert sliced == expected
    assert _wired_key_map(list(reversed(episodes))) == expected


def test_episode_model_wires_derived_key_not_raw_stratum_seed() -> None:
    loaded_model = object()
    episode = {
        "episode_id": "0" * 64,
        "policy_rng_seed": 2,
    }
    model = runner._episode_model(
        {
            "kind": "octo",
            "octo_class": FakeOctoInference,
            "loaded_model": loaded_model,
        },
        episode,
    )

    assert model.model is loaded_model
    assert model.init_rng == runner.octo_episode_rng_key(2, "0" * 64)
    assert model.init_rng != episode["policy_rng_seed"]
