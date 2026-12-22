"""Canonical parsing and aggregation for the LIBERO certification results."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


EPISODES_PER_CELL = 20
SEEDS = (0, 1, 2)
CANONICAL_CELLS = (
    (0.0, 0.0),
    (0.04, 0.0),
    (0.08, 0.0),
    (0.12, 0.0),
    (-0.08, 0.0),
    (0.0, -0.08),
)
OFF_SUPPORT_CELLS = CANONICAL_CELLS[1:]
CELL_NAMES = {
    (0.0, 0.0): "bench",
    (0.04, 0.0): "dx=+0.04,dy=0",
    (0.08, 0.0): "dx=+0.08,dy=0",
    (0.12, 0.0): "dx=+0.12,dy=0",
    (-0.08, 0.0): "dx=-0.08,dy=0",
    (0.0, -0.08): "dx=0,dy=-0.08",
}
POLICY_NAMES = {
    "vjepa": "VLA-JEPA",
    "pi05": "pi0.5",
    "smolvla_official_ckpt": "SmolVLA",
    "smolvlap_official_ckpt": "SmolVLA+",
    "pi0_official_ckpt": "pi0",
}
POLICY_ORDER = ("VLA-JEPA", "pi0.5", "SmolVLA", "SmolVLA+", "pi0")
DEFAULT_INPUT_FILENAMES = (
    "seed_ci_results.txt",
    "seed_vjepa_results.txt",
    "seed_3pol_results.txt",
    "seed_smol_results.txt",
)

_ROW_RE = re.compile(
    r"^policy=(?P<policy>\S+)\s+seed=(?P<seed>-?\d+)\s+"
    r"dx=(?P<dx>[-+\d.]+)\s+dy=(?P<dy>[-+\d.]+)\s*\|\s*"
    r"success=(?P<success>[^|]*)\|\s*exit=(?P<exit>-?\d+)\s*$"
)


class CertificationDataError(ValueError):
    """Raised when raw certification rows violate the canonical protocol."""


@dataclass(frozen=True)
class ResultRow:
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
class RejectedRow:
    raw_policy: str
    seed: int
    dx: float
    dy: float
    exit_code: int
    source: str
    line_number: int


@dataclass(frozen=True)
class ParsedResults:
    accepted: tuple[ResultRow, ...]
    rejected: tuple[RejectedRow, ...]
    input_sha256s: Mapping[str, str]

    def rejection_summary(self) -> dict:
        by_file: dict[str, int] = {name: 0 for name in self.input_sha256s}
        by_exit: dict[str, int] = {}
        by_raw_policy: dict[str, int] = {}
        for row in self.rejected:
            by_file[row.source] = by_file.get(row.source, 0) + 1
            key = str(row.exit_code)
            by_exit[key] = by_exit.get(key, 0) + 1
            by_raw_policy[row.raw_policy] = by_raw_policy.get(row.raw_policy, 0) + 1
        return {
            "total": len(self.rejected),
            "by_file": dict(sorted(by_file.items())),
            "by_exit_code": dict(sorted(by_exit.items())),
            "by_raw_policy": dict(sorted(by_raw_policy.items())),
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_input_paths(
    results_dir: Path, filenames: Sequence[str] = DEFAULT_INPUT_FILENAMES
) -> tuple[Path, ...]:
    return tuple(results_dir / name for name in filenames)


def _normalized_cell(dx: float, dy: float) -> tuple[float, float]:
    cell = (round(dx, 10), round(dy, 10))
    if cell not in CANONICAL_CELLS:
        raise CertificationDataError(f"non-canonical cell {cell}")
    return cell


def parse_result_files(paths: Sequence[Path]) -> ParsedResults:
    """Parse rows, rejecting every nonzero-exit row before reading its success."""

    accepted: list[ResultRow] = []
    rejected: list[RejectedRow] = []
    hashes: dict[str, str] = {}
    seen_names: set[str] = set()
    for path_like in paths:
        path = Path(path_like)
        if path.name in seen_names:
            raise CertificationDataError(f"duplicate input basename: {path.name}")
        seen_names.add(path.name)
        hashes[path.name] = sha256_file(path)
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            match = _ROW_RE.fullmatch(line.strip())
            if not match:
                raise CertificationDataError(f"malformed row {path.name}:{line_number}: {line}")
            raw_policy = match.group("policy")
            seed = int(match.group("seed"))
            dx = float(match.group("dx"))
            dy = float(match.group("dy"))
            exit_code = int(match.group("exit"))
            if exit_code != 0:
                rejected.append(
                    RejectedRow(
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
            if raw_policy not in POLICY_NAMES:
                raise CertificationDataError(
                    f"unknown accepted policy {raw_policy!r} at {path.name}:{line_number}"
                )
            success_text = match.group("success").strip()
            try:
                success = float(success_text)
            except ValueError as exc:
                raise CertificationDataError(
                    f"invalid accepted success at {path.name}:{line_number}: {success_text!r}"
                ) from exc
            if not np.isfinite(success) or not 0.0 <= success <= 1.0:
                raise CertificationDataError(
                    f"success outside [0, 1] at {path.name}:{line_number}: {success}"
                )
            recover_success_count(success, EPISODES_PER_CELL)
            cell = _normalized_cell(dx, dy)
            accepted.append(
                ResultRow(
                    policy=POLICY_NAMES[raw_policy],
                    seed=seed,
                    dx=cell[0],
                    dy=cell[1],
                    success=success,
                    source=path.name,
                    line_number=line_number,
                )
            )
    return ParsedResults(
        accepted=tuple(accepted),
        rejected=tuple(rejected),
        input_sha256s=dict(sorted(hashes.items())),
    )


def validate_complete(
    rows: Iterable[ResultRow],
    seeds: Sequence[int] = SEEDS,
    policies: Sequence[str] = POLICY_ORDER,
) -> dict[tuple[str, int, float, float], ResultRow]:
    """Require exactly len(policies) x len(seeds) x six canonical cells.

    Defaults reproduce the banked five-policy three-seed table exactly; the seed
    and policy axes are arguments only so a wider run can be validated with the
    same completeness rule instead of a looser one.
    """

    indexed: dict[tuple[str, int, float, float], ResultRow] = {}
    for row in rows:
        key = (row.policy, row.seed, row.dx, row.dy)
        if key in indexed:
            first = indexed[key]
            raise CertificationDataError(
                "duplicate accepted row "
                f"{key}: {first.source}:{first.line_number} and {row.source}:{row.line_number}"
            )
        indexed[key] = row

    expected = {
        (policy, seed, dx, dy)
        for policy in policies
        for seed in seeds
        for dx, dy in CANONICAL_CELLS
    }
    n_expected = len(policies) * len(seeds) * len(CANONICAL_CELLS)
    actual = set(indexed)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra or len(indexed) != n_expected:
        raise CertificationDataError(
            "canonical completeness assertion failed: "
            f"accepted={len(indexed)} expected={n_expected} missing={missing} extra={extra}"
        )
    return indexed


def policy_matrix(
    indexed: Mapping[tuple[str, int, float, float], ResultRow],
    policy: str,
    seeds: Sequence[int] = SEEDS,
) -> np.ndarray:
    """Return a seeds x canonical-cells success matrix."""

    return np.asarray(
        [
            [indexed[(policy, seed, dx, dy)].success for dx, dy in CANONICAL_CELLS]
            for seed in seeds
        ],
        dtype=float,
    )


def sample_sd(values: np.ndarray) -> float:
    return float(np.std(np.asarray(values, dtype=float), ddof=1))


def recover_success_count(success: float, episodes: int = EPISODES_PER_CELL) -> int:
    count = int(round(float(success) * episodes))
    if not np.isclose(success, count / episodes, atol=1e-9):
        raise CertificationDataError(
            f"success={success} is not recoverable as an integer count out of n={episodes}"
        )
    return count


def round_float(value: float, digits: int = 6) -> float:
    return round(float(value), digits)
