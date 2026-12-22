#!/usr/bin/env python3
"""Turn per-episode outcome records into the parsed table the analysis reads.

Inputs are the result files written by ``run_episodes.py`` (``results.json``
or ``results.jsonl``, any number of them). Every record is matched to its
episode in the episode list by ``episode_id``; its identifying fields must
equal the episode's, and its ``grasp``, ``lift`` and ``success`` outcomes must
be booleans. The output holds the records in episode-list order, a
completeness summary, the per-checkpoint success at each placement cell, and
the comparison of each checkpoint's parity episodes with the published
SimplerEnv success rates.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from common import ContractError, atomic_write_json, load_json_strict
from episodes import EPISODE_LIST_PATH, load_episode_list


# Fields a result record must carry beyond the episode's own fields.
OUTCOME_FIELDS = ("grasp", "lift", "success", "steps", "wall_time_seconds")


def _finite_nonnegative(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ContractError(f"{label} must be finite and nonnegative")
    return result


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta."""

    max_iterations = 300
    epsilon = 3e-14
    fp_min = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fp_min:
        d = fp_min
    d = 1.0 / d
    h = d
    for iteration in range(1, max_iterations + 1):
        m2 = 2 * iteration
        aa = (
            iteration
            * (b - iteration)
            * x
            / ((qam + m2) * (a + m2))
        )
        d = 1.0 + aa * d
        if abs(d) < fp_min:
            d = fp_min
        c = 1.0 + aa / c
        if abs(c) < fp_min:
            c = fp_min
        d = 1.0 / d
        h *= d * c
        aa = -(
            (a + iteration)
            * (qab + iteration)
            * x
            / ((a + m2) * (qap + m2))
        )
        d = 1.0 + aa * d
        if abs(d) < fp_min:
            d = fp_min
        c = 1.0 + aa / c
        if abs(c) < fp_min:
            c = fp_min
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= epsilon:
            return h
    raise ArithmeticError("incomplete-beta continued fraction did not converge")


def regularized_beta(x: float, a: float, b: float) -> float:
    if not (a > 0 and b > 0 and 0 <= x <= 1):
        raise ValueError("invalid regularized-beta arguments")
    if x == 0:
        return 0.0
    if x == 1:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_quantile(probability: float, a: float, b: float) -> float:
    if not 0 <= probability <= 1:
        raise ValueError("beta quantile probability must be in [0,1]")
    if probability == 0:
        return 0.0
    if probability == 1:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(200):
        middle = (low + high) / 2.0
        if regularized_beta(middle, a, b) < probability:
            low = middle
        else:
            high = middle
        if high - low <= 2e-15:
            break
    return (low + high) / 2.0


def clopper_pearson(
    successes: int, trials: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Two-sided exact Clopper--Pearson binomial interval."""

    if not (0 <= successes <= trials and trials > 0):
        raise ValueError("invalid binomial count")
    lower = (
        0.0
        if successes == 0
        else beta_quantile(alpha / 2.0, successes, trials - successes + 1)
    )
    upper = (
        1.0
        if successes == trials
        else beta_quantile(
            1.0 - alpha / 2.0,
            successes + 1,
            trials - successes,
        )
    )
    return lower, upper


def _score(records: Sequence[Mapping[str, Any]]) -> float:
    if not records:
        raise ContractError("cannot score an empty endpoint")
    return sum(int(record["success"]) for record in records) / len(records)


def build_parity_report(
    records: Sequence[Mapping[str, Any]],
    analysis_spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare each checkpoint's parity episodes with its published SimplerEnv rate.

    The published rates (``analysis_spec["parity_targets"]``) are the visual
    matching results of the SimplerEnv paper for the same checkpoints; the
    comparison uses the official protocol (RNG seed 0 for Octo) and reports
    the rate, its difference from the published value and an exact
    Clopper-Pearson interval.
    """

    endpoint = analysis_spec["standard_endpoint"]
    standing = analysis_spec["standing_orientation"]
    orientations = list(analysis_spec["orientations"])
    urdf_ids = list(analysis_spec["urdf_ids"])
    official_point_ids = list(analysis_spec["official_point_ids"])
    expected_combinations = {
        (orientation, urdf_id)
        for orientation in orientations
        for urdf_id in urdf_ids
    }
    expected_trials = len(expected_combinations) * len(official_point_ids)
    expected_standing_trials = len(urdf_ids) * len(official_point_ids)
    policy_reports: dict[str, Any] = {}
    for policy_id in analysis_spec["policy_ids"]:
        policy_rows = [
            record
            for record in records
            if record["endpoint"] == endpoint
            and record["policy_id"] == policy_id
        ]
        official_rows = (
            [
                record
                for record in policy_rows
                if record["policy_rng_seed"] == 0
            ]
            if policy_id == "octo_base"
            else policy_rows
        )
        expected_all_seed_trials = expected_trials * len(
            analysis_spec["policy_rng_seeds"][policy_id]
        )
        if len(policy_rows) != expected_all_seed_trials:
            raise ContractError(
                f"parity rows incomplete for {policy_id}: "
                f"{len(policy_rows)} != {expected_all_seed_trials}"
            )
        if len(official_rows) != expected_trials:
            raise ContractError(
                f"official parity run incomplete for {policy_id}: "
                f"{len(official_rows)} != {expected_trials}"
            )
        per_combination = []
        seen_combinations = set()
        expected_point_counter = Counter(official_point_ids)
        for orientation in orientations:
            for urdf_id in urdf_ids:
                combo_rows = [
                    record
                    for record in official_rows
                    if record["orientation"] == orientation
                    and record["urdf_id"] == urdf_id
                ]
                point_counter = Counter(
                    str(record["base_point_id"]) for record in combo_rows
                )
                if (
                    len(combo_rows) != len(official_point_ids)
                    or point_counter != expected_point_counter
                ):
                    raise ContractError(
                        "official parity combination is incomplete: "
                        f"{policy_id}/{orientation}/{urdf_id}"
                    )
                seen_combinations.add((orientation, urdf_id))
                combo_successes = sum(
                    int(record["success"]) for record in combo_rows
                )
                per_combination.append(
                    {
                        "orientation": orientation,
                        "urdf_id": urdf_id,
                        "successes": combo_successes,
                        "trials": len(combo_rows),
                        "rate": combo_successes / len(combo_rows),
                    }
                )
        if seen_combinations != expected_combinations:
            raise ContractError(f"official parity combination set drift for {policy_id}")
        target_values = analysis_spec["parity_targets"][policy_id]
        comparisons: dict[str, Any] = {}
        for label, rows, target in (
            ("aggregate", official_rows, float(target_values["aggregate"])),
            (
                "standing",
                [
                    record
                    for record in official_rows
                    if record["orientation"] == standing
                ],
                float(target_values["standing"]),
            ),
        ):
            successes = sum(int(record["success"]) for record in rows)
            trials = len(rows)
            expected_subset_trials = (
                expected_trials if label == "aggregate" else expected_standing_trials
            )
            if trials != expected_subset_trials:
                raise ContractError(
                    f"{policy_id} {label} parity trial count "
                    f"{trials} != {expected_subset_trials}"
                )
            rate = successes / trials
            signed_difference = rate - target
            cp_low, cp_high = clopper_pearson(successes, trials)
            comparisons[label] = {
                "successes": successes,
                "trials": trials,
                "rate": rate,
                "target": target,
                "signed_difference": signed_difference,
                "clopper_pearson_95": [cp_low, cp_high],
            }
        robustness_successes = sum(int(record["success"]) for record in policy_rows)
        robustness_trials = len(policy_rows)
        robustness_standing = [
            record
            for record in policy_rows
            if record["orientation"] == standing
        ]
        policy_reports[policy_id] = {
            "official_protocol_rng": (
                0 if policy_id == "octo_base" else "deterministic_one_pass"
            ),
            "published_comparison": comparisons,
            "three_seed_mean": (
                {
                    "aggregate": robustness_successes / robustness_trials,
                    "standing": _score(robustness_standing),
                }
                if policy_id == "octo_base"
                else None
            ),
            "per_combination_means": per_combination,
            "counts": {
                "n_trials": len(official_rows),
                "expected_trials": expected_trials,
                "n_combinations": len(per_combination),
                "expected_combinations": len(expected_combinations),
                "episodes_per_combination": len(official_point_ids),
            },
        }
    return {
        "protocol": "official SimplerEnv protocol, one pass, Octo RNG seed 0",
        "policies": policy_reports,
    }


def _collect_paths(
    explicit: Sequence[Path], results_dir: Path | None
) -> list[Path]:
    paths = list(explicit)
    if results_dir is not None:
        paths.extend(sorted(results_dir.glob("*.json")))
    if not paths:
        raise ContractError("at least one --result or --results-dir is required")
    return paths


def _validate_result_record(
    record: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    for field, expected_value in expected.items():
        if record.get(field) != expected_value:
            raise ContractError(
                f"result {expected['episode_id']} changed/missed episode "
                f"field {field!r}"
            )
    for field in ("grasp", "lift", "success"):
        if type(record.get(field)) is not bool:
            raise ContractError(f"result {field} must be a JSON boolean")
    _finite_nonnegative(record.get("wall_time_seconds"), "result wall time")
    steps = record.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ContractError("result steps must be a positive integer")


def _read_result_file(path: Path) -> list[Any]:
    """Return the record list of a results file (JSON array, JSON object, or JSON lines)."""

    if path.suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
        return records
    payload = load_json_strict(path)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "records"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise ContractError("results file is neither a record list nor an object with a results list")


def cell_success_table(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Successes and trials per endpoint, policy, seed, cell and URDF."""

    counts: dict[tuple[Any, ...], list[int]] = defaultdict(lambda: [0, 0])
    for record in records:
        key = (
            record["endpoint"],
            record["policy_id"],
            record["policy_rng_seed"],
            record["orientation"],
            record["canonical_cell_id"],
            record["urdf_id"],
            record["sim_freq"],
        )
        counts[key][0] += int(bool(record["success"]))
        counts[key][1] += 1
    return [
        {
            "endpoint": key[0],
            "policy_id": key[1],
            "policy_rng_seed": key[2],
            "orientation": key[3],
            "canonical_cell_id": key[4],
            "urdf_id": key[5],
            "sim_freq": key[6],
            "successes": value[0],
            "trials": value[1],
            "rate": value[0] / value[1],
        }
        for key, value in sorted(counts.items(), key=lambda item: [str(v) for v in item[0]])
    ]


def parse_results(
    manifest: Mapping[str, Any],
    result_paths: Sequence[Path],
    *,
    stage_endpoint: str | None = None,
) -> dict[str, Any]:
    """Match result records to the episode list and aggregate them.

    ``stage_endpoint`` restricts the expected episodes to one endpoint, so a
    single stage can be parsed on its own (the parity report needs the parity
    episodes; the reference selection needs the reference episodes).
    """

    all_episodes = list(manifest["episodes"])
    episodes = (
        all_episodes
        if stage_endpoint is None
        else [episode for episode in all_episodes if episode["endpoint"] == stage_endpoint]
    )
    episode_by_id = {episode["episode_id"]: episode for episode in episodes}
    parse_failures: list[dict[str, str]] = []
    structural_errors: list[dict[str, str]] = []
    canonical: dict[str, dict[str, Any]] = {}
    duplicate_ids: list[str] = []
    n_ignored = 0

    for input_index, path in enumerate(
        sorted((item.resolve() for item in result_paths), key=str)
    ):
        source_label = f"input_{input_index:04d}:{path.name}"
        try:
            raw_records = _read_result_file(path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            parse_failures.append(
                {"path": source_label, "error": f"{type(exc).__name__}: {exc}"}
            )
            continue
        except ContractError as exc:
            structural_errors.append({"path": source_label, "error": str(exc)})
            continue
        for raw in raw_records:
            try:
                if not isinstance(raw, dict):
                    raise ContractError("result record is not an object")
                episode_id = raw.get("episode_id")
                if episode_id not in episode_by_id:
                    if stage_endpoint is not None and isinstance(episode_id, str):
                        n_ignored += 1
                        continue
                    raise ContractError(
                        f"result record is outside the episode list: {episode_id!r}"
                    )
                _validate_result_record(raw, episode_by_id[str(episode_id)])
            except ContractError as exc:
                structural_errors.append({"path": source_label, "error": str(exc)})
                continue
            if episode_id in canonical:
                duplicate_ids.append(str(episode_id))
            else:
                canonical[str(episode_id)] = dict(raw)

    missing_ids = [
        episode["episode_id"]
        for episode in episodes
        if episode["episode_id"] not in canonical
    ]
    complete = not (missing_ids or duplicate_ids or parse_failures or structural_errors)
    ordered_records = [
        canonical[episode["episode_id"]]
        for episode in episodes
        if episode["episode_id"] in canonical
    ]
    result: dict[str, Any] = {
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "stage_endpoint": stage_endpoint,
        "completeness": {
            "n_expected": len(episodes),
            "n_records": len(canonical),
            "n_ignored_other_stages": n_ignored,
            "missing_episode_ids": missing_ids,
            "duplicate_episode_ids": sorted(set(duplicate_ids)),
            "parse_failures": parse_failures,
            "structural_errors": structural_errors,
        },
        "records": ordered_records,
        "cell_success": cell_success_table(ordered_records),
        "parity": None,
    }
    spec = manifest["analysis_spec"]
    if complete and stage_endpoint in (None, spec["standard_endpoint"]):
        result["parity"] = build_parity_report(ordered_records, spec)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=Path, default=EPISODE_LIST_PATH)
    parser.add_argument(
        "--result", type=Path, action="append", default=[],
        help="a results.json or results.jsonl file (repeatable)",
    )
    parser.add_argument(
        "--results-dir", type=Path,
        help="a directory whose *.json and *.jsonl files are all read",
    )
    parser.add_argument(
        "--stage", choices=("parity", "reference", "field"),
        help="parse only this stage's episodes (default: the whole list)",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = load_episode_list(args.episodes)
        paths = _collect_paths(args.result, args.results_dir)
        from episodes import STAGES

        stage_endpoint = None if args.stage is None else STAGES[args.stage]
        result = parse_results(manifest, paths, stage_endpoint=stage_endpoint)
        atomic_write_json(args.output, result)
    except (ContractError, OSError, ValueError) as exc:
        print(f"PARSE_ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    completeness = result["completeness"]
    print(
        "PARSE_STATUS "
        f"status={result['status']} "
        f"records={completeness['n_records']}/{completeness['n_expected']} "
        f"output={args.output.resolve()}",
        flush=True,
    )
    for item in completeness["structural_errors"][:20]:
        print(f"PARSE_STRUCTURAL_ERROR {item['path']}: {item['error']}")
    for item in completeness["parse_failures"][:20]:
        print(f"PARSE_FAILURE {item['path']}: {item['error']}")
    if result["parity"] is not None:
        for policy_id, report in result["parity"]["policies"].items():
            for name, comparison in report["published_comparison"].items():
                lower, upper = comparison["clopper_pearson_95"]
                print(
                    "PARITY "
                    f"policy={policy_id} subset={name} "
                    f"rate={comparison['rate']:.4f} "
                    f"published={comparison['target']:.3f} "
                    f"difference={comparison['signed_difference']:+.4f} "
                    f"cp95=[{lower:.4f},{upper:.4f}]",
                    flush=True,
                )
    return 0 if result["status"] == "COMPLETE" else 3


if __name__ == "__main__":
    raise SystemExit(main())
