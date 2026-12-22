#!/usr/bin/env python3
"""Offline helpers shared by the SimplerEnv real-robot-ordering scripts.

Nothing in this file imports the simulator, opens a network connection or
writes to disk at import time.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from pathlib import Path
from typing import Any, Mapping


PINNED_OCTO_HF_REPO = "rail-berkeley/octo-base"
PINNED_OCTO_HF_REVISION = "39d6c88fdbbcf6f841481a7d732f68c612d04609"
PINNED_T5_HF_REPO = "t5-base"
PINNED_T5_HF_REVISION = "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
CHECKPOINT_TREE_HASH_ALGORITHM = (
    "lc-all-c-find-dot-type-f-print0-sort-z-sha256sum-sha256sum-v2"
)
ARTIFACT_TREE_HASH_ALGORITHM = (
    "lc-all-c-find-L-dot-type-f-print0-sort-z-sha256sum-sha256sum-v2"
)
PINNED_BUILD_COMMITS = {
    "official_maniskill2_real2sim": (
        "ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682"
    ),
    "official_octo": "653c54acde686fde619855f2eac0dd6edad7116b",
    "official_simplerenv": "06accaca93535902d408da4855f21cece12bceb7",
}

# The fields that identify one episode of the episode list.
MANIFEST_KEY_FIELDS = (
    "endpoint",
    "orientation",
    "canonical_cell_id",
    "base_point_id",
    "urdf_id",
    "env_reset_seed",
    "sim_freq",
    "policy_id",
    "policy_rng_seed",
)
MANIFEST_ID_FIELDS = (*MANIFEST_KEY_FIELDS, "physical_state_id")

HEX64_CHARS = frozenset("0123456789abcdef")


class ContractError(RuntimeError):
    """A required property of the episode list or of a result record does not hold."""


def canonical_json_bytes(value: Any) -> bytes:
    """Return the UTF-8 canonical encoding used by every hash in this experiment.

    All scientific hashes use JSON values made only from strings, integers,
    booleans, null, arrays, and finite IEEE-754 values.  Sorted object keys and
    compact separators therefore provide a deterministic RFC-8785-compatible
    representation for the values emitted here.  Physical-state hashes use an
    array of exact decimal *strings*, avoiding number-format ambiguity.
    """

    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_files(path: Path, *, follow_symlinks: bool) -> list[tuple[str, Path]]:
    """Return ``find``-equivalent regular-file names and paths.

    The recursive implementation is deliberate: Python 3.10's ``Path.rglob``
    does not follow directory symlinks, while the artifact contract requires
    GNU ``find -L`` semantics and retains every link name in the aggregate.
    """

    root = path.resolve(strict=True)
    if not root.is_dir():
        raise ContractError(f"tree is not a directory: {root}")
    files: list[tuple[str, Path]] = []

    def visit(directory: Path, relative_dir: str, ancestors: frozenset[tuple[int, int]]) -> None:
        try:
            directory_stat = directory.stat()
        except OSError as exc:
            raise ContractError(f"cannot stat tree directory: {directory}") from exc
        identity = (int(directory_stat.st_dev), int(directory_stat.st_ino))
        if identity in ancestors:
            raise ContractError(f"directory symlink cycle in tree: {directory}")
        lineage = ancestors | {identity}
        try:
            entries = list(os.scandir(directory))
        except OSError as exc:
            raise ContractError(f"cannot scan tree directory: {directory}") from exc
        for entry in entries:
            relative = (
                entry.name
                if not relative_dir
                else f"{relative_dir}/{entry.name}"
            )
            entry_path = directory / entry.name
            try:
                item_stat = entry.stat(follow_symlinks=follow_symlinks)
            except FileNotFoundError:
                # ``find -L ... -type f`` omits a broken symlink.
                continue
            except OSError as exc:
                raise ContractError(f"cannot stat tree entry: {entry_path}") from exc
            if stat.S_ISREG(item_stat.st_mode):
                if follow_symlinks or not entry.is_symlink():
                    files.append((f"./{relative}", entry_path))
            elif stat.S_ISDIR(item_stat.st_mode):
                if follow_symlinks or not entry.is_symlink():
                    visit(entry_path, relative, lineage)

    visit(root, "", frozenset())
    files.sort(key=lambda item: os.fsencode(item[0]))
    return files


def _sha256_tree(path: Path, *, follow_symlinks: bool, label: str) -> str:
    files = _tree_files(path, follow_symlinks=follow_symlinks)
    if not files:
        raise ContractError(f"{label} directory has no regular files: {path}")
    aggregate = hashlib.sha256()
    for relative, item in files:
        escaped = relative.replace("\\", "\\\\").replace("\n", "\\n")
        prefix = "\\" if escaped != relative else ""
        aggregate.update(
            f"{prefix}{sha256_file(item)}  {escaped}\n".encode("utf-8")
        )
    return aggregate.hexdigest()


def sha256_checkpoint_tree(path: Path) -> str:
    """Hash a checkpoint directory like ``find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum``."""

    return _sha256_tree(
        path,
        follow_symlinks=False,
        label="checkpoint",
    )


def sha256_artifact_tree(
    path: Path,
    follow_symlinks: bool = True,
) -> str:
    """Reproduce the canonical artifact-tree command.

    With the default ``follow_symlinks=True`` this matches, from the tree
    root, ``find -L . -type f -print0 | sort -z | xargs -0 sha256sum |
    sha256sum``.  Link targets are read, but their link-relative names remain
    in the aggregate.
    """

    return _sha256_tree(
        path,
        follow_symlinks=follow_symlinks,
        label="artifact",
    )


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and not (set(value) - HEX64_CHARS)
    )


def require_sha256(value: Any, label: str) -> str:
    if not is_sha256(value):
        raise ContractError(f"{label} must be a lowercase 64-hex SHA256")
    return str(value)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically replace *path* with deterministic, strict JSON."""

    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved.with_name(f".{resolved.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, resolved)
    finally:
        if tmp.exists():
            tmp.unlink()


def episode_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    try:
        return tuple(record[field] for field in MANIFEST_KEY_FIELDS)
    except KeyError as exc:
        raise ContractError(f"episode key is missing {exc.args[0]!r}") from exc


def episode_identity(record: Mapping[str, Any]) -> tuple[Any, ...]:
    try:
        return tuple(record[field] for field in MANIFEST_ID_FIELDS)
    except KeyError as exc:
        raise ContractError(f"episode identity is missing {exc.args[0]!r}") from exc


def physical_state_id(record: Mapping[str, Any]) -> str:
    """Recompute the physical-state SHA256 of a record from its placement fields."""

    try:
        payload = [
            record["requested_x_decimal"],
            record["requested_y_decimal"],
            record["orientation"],
            record["urdf_id"],
            record["env_reset_seed"],
        ]
    except KeyError as exc:
        raise ContractError(
            f"physical-state identity is missing {exc.args[0]!r}"
        ) from exc
    return sha256_bytes(canonical_json_bytes(payload))


def validate_finite_number(value: Any, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ContractError(f"{label} must be finite")
    if minimum is not None and number < minimum:
        raise ContractError(f"{label} must be >= {minimum}")
    return number


def load_json_strict(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle, parse_constant=_reject_json_constant)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant is forbidden: {token}")


