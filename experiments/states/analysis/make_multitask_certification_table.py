#!/usr/bin/env python3
"""Build the canonical ten-task stress/reference-reached artifacts.

Every LIBERO-Object task reports the frozen VLA-JEPA reference mask (with
VLA-JEPA excluded from that ranking) and a row-wise leave-one-reference-out
(LOWO) mask formed from the best other policy at each cell.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from certification_data import (
    CANONICAL_CELLS,
    EPISODES_PER_CELL,
    OFF_SUPPORT_CELLS,
    POLICY_ORDER,
    SEEDS,
    CertificationDataError,
    ParsedResults,
    default_input_paths,
    parse_result_files,
    policy_matrix,
    recover_success_count,
    round_float,
    sample_sd,
    sha256_file,
    validate_complete,
)


RESULTS_DIR = Path("results")
OUTPUT_NAMES = (
    "multitask_certification.json",
    "multitask_certification.md",
    "multitask_certification.tex",
    "multitask_hero.csv",
)
TASK_IDS = tuple(range(10))
MULTITASK_IDS = tuple(range(1, 10))
CERTIFICATION_THRESHOLD = 0.75
VLAJEPA_WITNESS = "vlajepa_witness"
LOWO = "lowo"

POLICY_ALIASES = {
    "vlajepa_official_ckpt": "VLA-JEPA",
    "pi05_libero_ckpt": "pi0.5",
    "smolvla_official_ckpt": "SmolVLA",
    "smolvlap_official_ckpt": "SmolVLA+",
    "pi0_official_ckpt": "pi0",
}
DISPLAY_POLICY_ORDER = ("pi0", "pi0.5", "SmolVLA", "SmolVLA+", "VLA-JEPA")

CELL_SHORT_NAMES = {
    (0.0, 0.0): "bench",
    (0.04, 0.0): "+4x",
    (0.08, 0.0): "+8x",
    (0.12, 0.0): "+12x",
    (-0.08, 0.0): "-8x",
    (0.0, -0.08): "-8y",
}

_MT_ROW_RE = re.compile(
    r"^task=(?P<task>\d+)\s+policy=(?P<policy>\S+)\s+seed=(?P<seed>-?\d+)\s+"
    r"dx=(?P<dx>[-+\d.]+)\s+dy=(?P<dy>[-+\d.]+)\s*\|\s*"
    r"success=(?P<success>[^|]*)\|\s*exit=(?P<exit>-?\d+)\s*$"
)


class MultiTaskCertificationError(CertificationDataError):
    """Raised when a multi-task raw or certification mask violates the contract."""


@dataclass(frozen=True)
class MultiTaskRow:
    task: int
    policy: str
    seed: int
    dx: float
    dy: float
    success: float
    source: str
    line_number: int

    @property
    def cell(self) -> tuple[float, float]:
        return (self.dx, self.dy)


@dataclass(frozen=True)
class RejectedMultiTaskRow:
    task: int
    raw_policy: str
    seed: int
    dx: float
    dy: float
    exit_code: int
    source: str
    line_number: int


@dataclass(frozen=True)
class ParsedMultiTaskResults:
    task: int
    accepted: tuple[MultiTaskRow, ...]
    rejected: tuple[RejectedMultiTaskRow, ...]
    input_sha256s: Mapping[str, str]

    def rejection_summary(self) -> dict:
        by_exit: dict[str, int] = {}
        by_policy: dict[str, int] = {}
        for row in self.rejected:
            by_exit[str(row.exit_code)] = by_exit.get(str(row.exit_code), 0) + 1
            by_policy[row.raw_policy] = by_policy.get(row.raw_policy, 0) + 1
        return {
            "total": len(self.rejected),
            "by_file": {name: len(self.rejected) for name in self.input_sha256s},
            "by_exit_code": dict(sorted(by_exit.items())),
            "by_raw_policy": dict(sorted(by_policy.items())),
        }


def default_multitask_paths(results_dir: Path = RESULTS_DIR) -> dict[int, Path]:
    """Return the canonical task-1 through task-9 raw paths."""

    results_dir = Path(results_dir)
    return {
        task_id: results_dir / f"mt5_t{task_id}_results.txt"
        for task_id in MULTITASK_IDS
    }


def _normalized_cell(dx: float, dy: float) -> tuple[float, float]:
    cell = (round(float(dx), 10), round(float(dy), 10))
    if cell not in CANONICAL_CELLS:
        raise MultiTaskCertificationError(f"non-canonical cell {cell}")
    return cell


def parse_multitask_file(path: Path, expected_task: int) -> ParsedMultiTaskResults:
    """Parse one task raw, rejecting nonzero exits before parsing success."""

    path = Path(path)
    accepted: list[MultiTaskRow] = []
    rejected: list[RejectedMultiTaskRow] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        match = _MT_ROW_RE.fullmatch(line.strip())
        if match is None:
            raise MultiTaskCertificationError(
                f"malformed row {path.name}:{line_number}: {line}"
            )
        task = int(match.group("task"))
        if task != expected_task:
            raise MultiTaskCertificationError(
                f"unexpected task={task} at {path.name}:{line_number}; expected {expected_task}"
            )
        raw_policy = match.group("policy")
        seed = int(match.group("seed"))
        dx = float(match.group("dx"))
        dy = float(match.group("dy"))
        exit_code = int(match.group("exit"))
        if exit_code != 0:
            rejected.append(
                RejectedMultiTaskRow(
                    task=task,
                    raw_policy=raw_policy,
                    seed=seed,
                    dx=dx,
                    dy=dy,
                    exit_code=exit_code,
                    source=path.name,
                    line_number=line_number,
                )
            )
            continue
        if raw_policy not in POLICY_ALIASES:
            raise MultiTaskCertificationError(
                f"unknown accepted policy {raw_policy!r} at {path.name}:{line_number}"
            )
        success_text = match.group("success").strip()
        try:
            success = float(success_text)
        except ValueError as exc:
            raise MultiTaskCertificationError(
                f"invalid accepted success at {path.name}:{line_number}: {success_text!r}"
            ) from exc
        if not np.isfinite(success) or not 0.0 <= success <= 1.0:
            raise MultiTaskCertificationError(
                f"success outside [0, 1] at {path.name}:{line_number}: {success}"
            )
        recover_success_count(success, EPISODES_PER_CELL)
        cell = _normalized_cell(dx, dy)
        accepted.append(
            MultiTaskRow(
                task=task,
                policy=POLICY_ALIASES[raw_policy],
                seed=seed,
                dx=cell[0],
                dy=cell[1],
                success=success,
                source=path.name,
                line_number=line_number,
            )
        )
    return ParsedMultiTaskResults(
        task=expected_task,
        accepted=tuple(accepted),
        rejected=tuple(rejected),
        input_sha256s={path.name: sha256_file(path)},
    )


def validate_multitask_complete(
    parsed: ParsedMultiTaskResults,
) -> dict[tuple[str, int, float, float], MultiTaskRow]:
    indexed: dict[tuple[str, int, float, float], MultiTaskRow] = {}
    for row in parsed.accepted:
        key = (row.policy, row.seed, row.dx, row.dy)
        if key in indexed:
            first = indexed[key]
            raise MultiTaskCertificationError(
                "duplicate accepted row "
                f"{key}: {first.source}:{first.line_number} and {row.source}:{row.line_number}"
            )
        indexed[key] = row
    expected = {
        (policy, seed, dx, dy)
        for policy in POLICY_ORDER
        for seed in SEEDS
        for dx, dy in CANONICAL_CELLS
    }
    missing = sorted(expected - set(indexed))
    extra = sorted(set(indexed) - expected)
    if missing or extra or len(indexed) != 5 * 3 * 6:
        raise MultiTaskCertificationError(
            "canonical multi-task completeness assertion failed: "
            f"accepted={len(indexed)} expected=90 missing={missing} extra={extra}"
        )
    return indexed


def _matrix_from_multitask(
    indexed: Mapping[tuple[str, int, float, float], MultiTaskRow], policy: str
) -> np.ndarray:
    return np.asarray(
        [
            [indexed[(policy, seed, dx, dy)].success for dx, dy in CANONICAL_CELLS]
            for seed in SEEDS
        ],
        dtype=float,
    )


def _metric(values: np.ndarray, cells: Sequence[tuple[float, float]]) -> dict:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {
            "per_seed": [None for _ in SEEDS],
            "mean": None,
            "sd": None,
            "cells": 0,
        }
    if values.shape != (len(SEEDS),):
        raise MultiTaskCertificationError(f"metric expected {len(SEEDS)} seed values, got {values.shape}")
    return {
        "per_seed": [round_float(value) for value in values],
        "mean": round_float(np.mean(values)),
        "sd": round_float(sample_sd(values)),
        "cells": len(cells),
    }


def _field_metric(matrix: np.ndarray, cells: Sequence[tuple[float, float]]) -> dict:
    if not cells:
        return _metric(np.asarray([], dtype=float), cells)
    indices = [CANONICAL_CELLS.index(cell) for cell in cells]
    return _metric(np.mean(matrix[:, indices], axis=1), cells)


def _per_cell_payload(matrix: np.ndarray) -> list[dict]:
    rows = []
    for cell_index, cell in enumerate(CANONICAL_CELLS):
        values = matrix[:, cell_index]
        rows.append(
            {
                "cell": CELL_SHORT_NAMES[cell],
                "dx": cell[0],
                "dy": cell[1],
                "per_seed": [round_float(value) for value in values],
                "mean": round_float(np.mean(values)),
                "sd": round_float(sample_sd(values)),
            }
        )
    return rows


def _cells_payload(cells: Sequence[tuple[float, float]]) -> list[dict]:
    return [
        {"cell": CELL_SHORT_NAMES[cell], "dx": cell[0], "dy": cell[1]}
        for cell in cells
    ]


def _mask_payload(
    cells: Sequence[tuple[float, float]],
    witness_means: Mapping[tuple[float, float], float],
    witnesses: Mapping[tuple[float, float], Sequence[str]] | None = None,
) -> dict:
    all_cells = []
    certified_set = set(cells)
    for cell in OFF_SUPPORT_CELLS:
        row = {
            "cell": CELL_SHORT_NAMES[cell],
            "dx": cell[0],
            "dy": cell[1],
            "witness_mean": round_float(witness_means[cell]),
            "certified": cell in certified_set,
        }
        if witnesses is not None:
            row["best_other_witnesses"] = list(witnesses[cell])
        all_cells.append(row)
    return {
        "threshold": CERTIFICATION_THRESHOLD,
        "threshold_rule": "mean success >= 0.75",
        "certified_cells": _cells_payload(cells),
        "certified_count": len(cells),
        "uncertified_count": len(OFF_SUPPORT_CELLS) - len(cells),
        "cell_decisions": all_cells,
    }


def _ranking(policies: Mapping[str, Mapping], variant: str, excluded: Iterable[str] = ()) -> list[dict]:
    excluded_set = set(excluded)
    rows = []
    for policy_index, policy in enumerate(POLICY_ORDER):
        if policy in excluded_set:
            continue
        metric = policies[policy]["certified_fields"][variant]
        if metric["mean"] is None:
            continue
        rows.append((policy, float(metric["mean"]), policy_index, metric["cells"]))
    rows.sort(key=lambda item: (-item[1], item[2]))
    return [
        {"rank": rank, "policy": policy, "mean": mean, "cells": cells}
        for rank, (policy, mean, _, cells) in enumerate(rows, start=1)
    ]


def _task0_matrices(parsed: ParsedResults) -> dict[str, np.ndarray]:
    indexed = validate_complete(parsed.accepted)
    return {policy: policy_matrix(indexed, policy) for policy in POLICY_ORDER}


def _base_policy_payload(matrix: np.ndarray) -> dict:
    return {
        "bench": _metric(matrix[:, 0], (CANONICAL_CELLS[0],)),
        "stress_field": _field_metric(matrix, OFF_SUPPORT_CELLS),
        "per_cell": _per_cell_payload(matrix),
        "certified_fields": {},
    }


def _best_other_mask(
    matrices: Mapping[str, np.ndarray], target_policy: str
) -> tuple[tuple[tuple[float, float], ...], dict[tuple[float, float], float], dict]:
    means = {policy: np.mean(matrix, axis=0) for policy, matrix in matrices.items()}
    cells: list[tuple[float, float]] = []
    best_means: dict[tuple[float, float], float] = {}
    witnesses: dict[tuple[float, float], tuple[str, ...]] = {}
    for cell in OFF_SUPPORT_CELLS:
        cell_index = CANONICAL_CELLS.index(cell)
        candidates = [policy for policy in POLICY_ORDER if policy != target_policy]
        best = max(float(means[policy][cell_index]) for policy in candidates)
        best_policies = tuple(
            policy
            for policy in candidates
            if np.isclose(float(means[policy][cell_index]), best, atol=1e-12)
        )
        if target_policy in best_policies:
            raise MultiTaskCertificationError("LOWO invariant violated: target selected as witness")
        best_means[cell] = best
        witnesses[cell] = best_policies
        if best >= CERTIFICATION_THRESHOLD:
            cells.append(cell)
    return tuple(cells), best_means, witnesses


def aggregate_matrices(matrices: Mapping[str, np.ndarray]) -> dict:
    """Aggregate one task under the shared peer-reference and LOWO contract."""

    if set(matrices) != set(POLICY_ORDER):
        raise MultiTaskCertificationError(
            f"matrix policies {sorted(matrices)} do not match {list(POLICY_ORDER)}"
        )
    witness_matrix = matrices["VLA-JEPA"]
    witness_means = {
        cell: float(np.mean(witness_matrix[:, CANONICAL_CELLS.index(cell)]))
        for cell in OFF_SUPPORT_CELLS
    }
    witness_cells = tuple(
        cell for cell in OFF_SUPPORT_CELLS if witness_means[cell] >= CERTIFICATION_THRESHOLD
    )

    policies = {}
    lowo_masks = {}
    for policy in POLICY_ORDER:
        row = _base_policy_payload(matrices[policy])
        row["certified_fields"][VLAJEPA_WITNESS] = _field_metric(
            matrices[policy], witness_cells
        )
        lowo_cells, lowo_means, lowo_witnesses = _best_other_mask(matrices, policy)
        row["certified_fields"][LOWO] = _field_metric(matrices[policy], lowo_cells)
        policies[policy] = row
        lowo_masks[policy] = _mask_payload(lowo_cells, lowo_means, lowo_witnesses)

    variants = {
        VLAJEPA_WITNESS: {
            "label": "witness-excluded",
            "ranking_label": "VLA-JEPA-as-witness (witness-excluded)",
            "witness": "VLA-JEPA",
            "witness_ranked": False,
            "ranking_excluded": ["VLA-JEPA"],
            "mask": _mask_payload(witness_cells, witness_means),
            "ranking": _ranking(policies, VLAJEPA_WITNESS, excluded=("VLA-JEPA",)),
        },
        LOWO: {
            "label": "LOWO",
            "ranking_label": "leave-one-witness-out",
            "witness": "per-cell best other policy",
            "witness_ranked": True,
            "row_masks": lowo_masks,
            "ranking": _ranking(policies, LOWO),
        },
    }
    return {"policies": policies, "variants": variants, "display_variant": VLAJEPA_WITNESS}


def aggregate_task0(parsed: ParsedResults) -> dict:
    return aggregate_matrices(_task0_matrices(parsed))


def aggregate_multitask(parsed: ParsedMultiTaskResults) -> dict:
    indexed = validate_multitask_complete(parsed)
    matrices = {
        policy: _matrix_from_multitask(indexed, policy) for policy in POLICY_ORDER
    }
    return aggregate_matrices(matrices)


def _headline_inversion(task: Mapping, variant: str) -> dict:
    lower_bench_policy = "pi0.5"
    competitors = ("SmolVLA+", "pi0")
    lower_bench = task["policies"][lower_bench_policy]["bench"]["mean"]
    lower_certified = task["policies"][lower_bench_policy]["certified_fields"][variant][
        "mean"
    ]
    comparisons = []
    for competitor in competitors:
        competitor_bench = task["policies"][competitor]["bench"]["mean"]
        competitor_certified = task["policies"][competitor]["certified_fields"][variant][
            "mean"
        ]
        survives = bool(
            lower_certified is not None
            and competitor_certified is not None
            and lower_bench < competitor_bench
            and lower_certified > competitor_certified
        )
        comparisons.append(
            {
                "lower_bench_policy": lower_bench_policy,
                "higher_bench_policy": competitor,
                "bench": {
                    lower_bench_policy: lower_bench,
                    competitor: competitor_bench,
                },
                "certified_field": {
                    lower_bench_policy: lower_certified,
                    competitor: competitor_certified,
                },
                "ordering_inverted": survives,
            }
        )
    return {
        "variant": variant,
        "claim": "benchmark-to-reference-certified-field ordering inversion",
        "survives": all(row["ordering_inverted"] for row in comparisons),
        "comparisons": comparisons,
    }


def _metadata(
    task0: ParsedResults,
    multitask: Mapping[int, ParsedMultiTaskResults],
) -> dict:
    if set(multitask) != set(MULTITASK_IDS):
        raise MultiTaskCertificationError(
            f"metadata tasks {sorted(multitask)} do not match {list(MULTITASK_IDS)}"
        )
    hashes = dict(task0.input_sha256s)
    for task_id in MULTITASK_IDS:
        hashes.update(multitask[task_id].input_sha256s)
    accepted_rows = {"task0": len(task0.accepted)}
    rejected_rows = {"task0": task0.rejection_summary()}
    for task_id in MULTITASK_IDS:
        accepted_rows[f"task{task_id}"] = len(multitask[task_id].accepted)
        rejected_rows[f"task{task_id}"] = multitask[task_id].rejection_summary()
    accepted_rows["total"] = sum(accepted_rows.values())
    return {
        "certification_threshold": CERTIFICATION_THRESHOLD,
        "episodes_per_cell": EPISODES_PER_CELL,
        "seeds": list(SEEDS),
        "task_ids": list(TASK_IDS),
        "accepted_rows": accepted_rows,
        "rejected_rows": rejected_rows,
        "input_sha256s": dict(sorted(hashes.items())),
    }


def _format_seed_values(values: Sequence[float | None]) -> str:
    return "[" + ", ".join("-" if value is None else _format_number(value) for value in values) + "]"


def _format_number(value: float, digits: int = 3) -> str:
    quantum = Decimal(1).scaleb(-digits)
    return format(Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP), f".{digits}f")


def _format_metric(metric: Mapping) -> str:
    if metric["mean"] is None:
        return "- (0 cells)"
    return (
        f"{_format_number(metric['mean'])} ± {_format_number(metric['sd'])} "
        f"{_format_seed_values(metric['per_seed'])} ({metric['cells']} cells)"
    )


def _mask_names(mask: Mapping) -> str:
    names = [row["cell"] for row in mask["certified_cells"]]
    return "{" + ", ".join(names) + "}" if names else "∅"


def markdown_text(payload: Mapping) -> str:
    lines = ["<!-- GENERATED by scripts/make_multitask_certification_table.py; do not hand-edit. -->"]
    for filename, digest in payload["metadata"]["input_sha256s"].items():
        lines.append(f"<!-- input_sha256 {filename} {digest} -->")
    lines.extend(
        [
            "# Canonical multi-task certification table",
            "",
            "All successful rows use `exit=0`; nonzero-exit rows are rejected before their success field is parsed. "
            "Each metric is computed per seed and then summarized across the three seeds (sample SD).",
            "",
            "- **STRESS field:** all five pre-defined off-support probe cells.",
            "- **CERTIFIED field:** only cells whose VLA-JEPA three-seed mean success is `>=0.75`.",
            "- All ten tasks show the VLA-JEPA `witness-excluded` and row-wise `LOWO` variants side by side.",
            "",
        ]
    )
    for task_number in TASK_IDS:
        task_id = str(task_number)
        task = payload["tasks"][task_id]
        lines.extend([f"## Task {task_id}", ""])
        mask = task["variants"][VLAJEPA_WITNESS]["mask"]
        lines.append(
            f"VLA-JEPA witness mask: **{_mask_names(mask)}** "
            f"({mask['certified_count']}/5 certified; {mask['uncertified_count']} uncertified). "
            "VLA-JEPA is diagnostic-only and absent from this variant's certified ranking."
        )
        lines.extend(
            [
                "",
                "| policy | bench | STRESS field (5) | CERTIFIED: witness-excluded | CERTIFIED: LOWO | LOWO mask |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for policy in DISPLAY_POLICY_ORDER:
            row = task["policies"][policy]
            witness_value = _format_metric(row["certified_fields"][VLAJEPA_WITNESS])
            if policy == "VLA-JEPA":
                witness_value += " †"
            lowo_mask = task["variants"][LOWO]["row_masks"][policy]
            lines.append(
                f"| {policy} | {_format_metric(row['bench'])} | "
                f"{_format_metric(row['stress_field'])} | {witness_value} | "
                f"{_format_metric(row['certified_fields'][LOWO])} | {_mask_names(lowo_mask)} |"
            )
        lines.extend(
            [
                "",
                "† witness diagnostic shown for completeness; **witness-excluded** from ranking.",
            ]
        )
        lines.append("")
    lines.append("Input hashes and the full masks/per-cell values are stored in `multitask_certification.json`.")
    lines.append("")
    return "\n".join(lines)


def _latex_metric(metric: Mapping) -> str:
    if metric["mean"] is None:
        return r"$\emptyset$"
    return f"{_format_number(metric['mean'])} $\\pm$ {_format_number(metric['sd'])}"


def latex_text(payload: Mapping) -> str:
    latex_names = {
        "VLA-JEPA": "VLA-JEPA",
        "pi0.5": r"$\pi_{0.5}$",
        "SmolVLA": "SmolVLA",
        "SmolVLA+": r"SmolVLA$^{+}$",
        "pi0": r"$\pi_0$",
    }
    lines = ["% GENERATED by scripts/make_multitask_certification_table.py; do not hand-edit."]
    for filename, digest in payload["metadata"]["input_sha256s"].items():
        lines.append(f"% input_sha256 {filename} {digest}")
    lines.extend(
        [
            r"\begin{tabular}{llcccc}",
            r"\toprule",
            r"Task & Policy & $B_\pi$ & $F^{\mathrm{stress}}_\pi$ & $F^{\mathrm{cert}}_\pi$ (primary) & $F^{\mathrm{cert}}_\pi$ (LOWO) \\",
            r"\midrule",
        ]
    )
    for task_number in TASK_IDS:
        task_id = str(task_number)
        task = payload["tasks"][task_id]
        for policy in DISPLAY_POLICY_ORDER:
            row = task["policies"][policy]
            witness = row["certified_fields"][VLAJEPA_WITNESS]
            lowo = row["certified_fields"][LOWO]
            marker = r"$^{\dagger}$" if policy == "VLA-JEPA" else ""
            lines.append(
                f"{task_id} & {latex_names[policy]} & {_latex_metric(row['bench'])} & "
                f"{_latex_metric(row['stress_field'])} & {_latex_metric(witness)}{marker} & "
                f"{_latex_metric(lowo)} \\\\"
            )
        if task_number != TASK_IDS[-1]:
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\multicolumn{6}{l}{\scriptsize $\dagger$ VLA-JEPA diagnostic only; excluded from the VLA-JEPA-witness ranking. LOWO uses the best other policy per cell.} \\",
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    return "\n".join(lines)


def csv_text(payload: Mapping) -> str:
    buffer = io.StringIO(newline="")
    buffer.write("# GENERATED by scripts/make_multitask_certification_table.py; do not hand-edit.\n")
    for filename, digest in payload["metadata"]["input_sha256s"].items():
        buffer.write(f"# input_sha256 {filename} {digest}\n")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "task",
            "variant",
            "variant_label",
            "policy",
            "ranking_eligible",
            "seed",
            "bench",
            "stress_field",
            "certified_field",
            "certified_cells",
            "uncertified_cells",
            "mask",
        ]
    )
    for task_number in TASK_IDS:
        task_id = str(task_number)
        task = payload["tasks"][task_id]
        variants = (VLAJEPA_WITNESS, LOWO)
        for variant in variants:
            descriptor = task["variants"][variant]
            for policy in POLICY_ORDER:
                policy_row = task["policies"][policy]
                metric = policy_row["certified_fields"][variant]
                mask = descriptor["mask"] if variant != LOWO else descriptor["row_masks"][policy]
                eligible = not (variant == VLAJEPA_WITNESS and policy == "VLA-JEPA")
                for seed_index, seed in enumerate(SEEDS):
                    value = metric["per_seed"][seed_index]
                    writer.writerow(
                        [
                            task_id,
                            variant,
                            descriptor["label"],
                            policy,
                            str(eligible).lower(),
                            seed,
                            f"{policy_row['bench']['per_seed'][seed_index]:.6f}",
                            f"{policy_row['stress_field']['per_seed'][seed_index]:.6f}",
                            "" if value is None else f"{value:.6f}",
                            mask["certified_count"],
                            mask["uncertified_count"],
                            ";".join(row["cell"] for row in mask["certified_cells"]),
                        ]
                    )
    return buffer.getvalue()


def generate_artifacts(
    task0_paths: Sequence[Path],
    multitask_paths: Mapping[int, Path],
) -> tuple[dict[str, str], dict]:
    parsed0 = parse_result_files(task0_paths)
    validate_complete(parsed0.accepted)
    if set(multitask_paths) != set(MULTITASK_IDS):
        raise MultiTaskCertificationError(
            f"task paths {sorted(multitask_paths)} do not match {list(MULTITASK_IDS)}"
        )
    parsed_tasks = {}
    for task_id in MULTITASK_IDS:
        parsed = parse_multitask_file(multitask_paths[task_id], expected_task=task_id)
        validate_multitask_complete(parsed)
        parsed_tasks[task_id] = parsed

    tasks = {"0": aggregate_task0(parsed0)}
    tasks.update(
        {
            str(task_id): aggregate_multitask(parsed_tasks[task_id])
            for task_id in MULTITASK_IDS
        }
    )
    tasks["2"]["headline_inversion"] = {
        variant: _headline_inversion(tasks["2"], variant)
        for variant in (VLAJEPA_WITNESS, LOWO)
    }
    payload = {
        "schema": "libero-multitask-certification-v2",
        "metadata": _metadata(parsed0, parsed_tasks),
        "definitions": {
            "bench": "success at dx=0,dy=0",
            "stress_field": "per-seed mean over all five pre-defined off-support probe cells",
            "certified_field": "per-seed mean over only witness-certified off-support cells",
            "vlajepa_witness": "for every task, a cell is certified iff VLA-JEPA three-seed mean >=0.75; VLA-JEPA is excluded from ranking",
            "lowo": "for each target-policy row and cell, certify iff the maximum three-seed mean among other policies >=0.75",
            "sd": "sample standard deviation across three seed-level estimates (ddof=1)",
        },
        "policy_order": list(POLICY_ORDER),
        "canonical_cells": _cells_payload(CANONICAL_CELLS),
        "tasks": tasks,
    }
    artifacts = {
        "multitask_certification.json": json.dumps(
            payload, indent=2, sort_keys=True, ensure_ascii=False
        )
        + "\n",
        "multitask_certification.md": markdown_text(payload),
        "multitask_certification.tex": latex_text(payload),
        "multitask_hero.csv": csv_text(payload),
    }
    return artifacts, payload


def write_artifacts(artifacts: Mapping[str, str], output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_NAMES:
        (output_dir / name).write_text(artifacts[name])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    for task_id in MULTITASK_IDS:
        parser.add_argument(f"--task{task_id}", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    task_paths = default_multitask_paths(args.results_dir)
    for task_id in MULTITASK_IDS:
        override = getattr(args, f"task{task_id}")
        if override is not None:
            task_paths[task_id] = override
    try:
        artifacts, payload = generate_artifacts(
            default_input_paths(args.results_dir), task_paths
        )
        write_artifacts(artifacts, args.output_dir)
    except (CertificationDataError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    expected_rows = len(TASK_IDS) * len(POLICY_ORDER) * len(SEEDS) * len(CANONICAL_CELLS)
    print(
        f"accepted rows: {payload['metadata']['accepted_rows']['total']} "
        f"(expected {expected_rows})"
    )
    for task_id in TASK_IDS:
        print(
            f"task {task_id} rejected rows (exit != 0): "
            f"{payload['metadata']['rejected_rows']['task' + str(task_id)]['total']}"
        )
    for name in OUTPUT_NAMES:
        print(f"wrote {args.output_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
