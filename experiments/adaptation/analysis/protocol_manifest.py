#!/usr/bin/env python3
"""Canonical LIBERO-Object protocol manifests and their three independent hashes.

The evaluation protocol, loaded policy pipeline, and complete run provenance
have different equality semantics.  Keeping their digests separate permits a
candidate checkpoint to differ while making evaluation drift a hard failure.

Manifest v2 files are canonical JSON and carry a detached SHA-256 file.  The
loader rejects pretty-printed/reordered JSON rather than silently normalising
it because the detached digest is an artifact identity, not merely a checksum
of some equivalent JSON value.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


MANIFEST_SCHEMA_V2 = "libero_object_support.protocol_manifest.v2"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

EVALUATION_REQUIRED = (
    "suite",
    "task_id",
    "environment_lock_sha256",
    "cells",
    "state_bank_sha256",
    "initial_states",
    "evaluation_seeds",
    "episodes_per_cell",
    "rs_idx",
    "n_action_steps",
    "episode_horizon",
    "success_evaluator_sha256",
)

POLICY_REQUIRED = (
    "checkpoint_sha256",
    "checkpoint_members",
    "processor_graph_sha256",
    "image_preprocessing_sha256",
    "action_normalization_sha256",
    "action_unnormalization_sha256",
    "loader_version",
    "loader_sha256",
    "interpolated_statistics",
)

HASH_FIELDS = (
    "evaluation_protocol_sha256",
    "policy_pipeline_sha256",
    "run_sha256",
)


class ManifestError(ValueError):
    """Base class for a malformed or unsealed manifest."""


class ManifestIntegrityError(ManifestError):
    """The internal or detached digest does not match the bytes/components."""


class NoncanonicalJSONError(ManifestIntegrityError):
    """The JSON value is valid but its byte serialization is not canonical."""


def _reject_nonfinite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ManifestError("non-finite number at %s" % path)
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ManifestError("non-string JSON key at %s" % path)
            _reject_nonfinite(child, "%s.%s" % (path, key))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_nonfinite(child, "%s[%d]" % (path, index))


def canonical_json_bytes(value: Any) -> bytes:
    """Return the one allowed UTF-8 representation for a manifest value."""

    _reject_nonfinite(value)
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestError("%s must be a JSON object" % label)
    return value


def _require_fields(value: Mapping[str, Any], fields: Tuple[str, ...], label: str) -> None:
    missing = [field for field in fields if field not in value]
    if missing:
        raise ManifestError("%s missing fields: %s" % (label, ", ".join(missing)))


def _require_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ManifestError("%s must be a lowercase SHA-256" % label)
    return value


def _declared_stat_names(pipeline: Mapping[str, Any]) -> set:
    declared = set()
    for entry in pipeline.get("interpolated_statistics", []):
        if isinstance(entry, str):
            declared.add(entry)
        elif isinstance(entry, Mapping) and isinstance(entry.get("path"), str):
            declared.add(entry["path"])
    for entry in pipeline.get("declared_ft_only_processor_keys", []):
        if isinstance(entry, str):
            declared.add(entry)
    return declared


def validate_evaluation_protocol(protocol: Mapping[str, Any]) -> Dict[str, Any]:
    protocol = _require_mapping(protocol, "evaluation_protocol")
    _require_fields(protocol, EVALUATION_REQUIRED, "evaluation_protocol")
    if not isinstance(protocol["suite"], str) or not protocol["suite"]:
        raise ManifestError("evaluation_protocol.suite must be non-empty")
    for field in ("task_id", "episodes_per_cell", "rs_idx", "n_action_steps", "episode_horizon"):
        if not isinstance(protocol[field], int) or isinstance(protocol[field], bool):
            raise ManifestError("evaluation_protocol.%s must be an integer" % field)
    if protocol["episodes_per_cell"] <= 0 or protocol["episode_horizon"] <= 0:
        raise ManifestError("episode counts/horizon must be positive")
    for field in (
        "environment_lock_sha256",
        "state_bank_sha256",
        "success_evaluator_sha256",
    ):
        _require_sha(protocol[field], "evaluation_protocol.%s" % field)

    cells = protocol["cells"]
    if not isinstance(cells, list) or not cells:
        raise ManifestError("evaluation_protocol.cells must be a non-empty list")
    cell_ids = []
    for index, cell in enumerate(cells):
        cell = _require_mapping(cell, "evaluation_protocol.cells[%d]" % index)
        _require_fields(cell, ("cell_id", "dx", "dy"), "cell")
        if not isinstance(cell["cell_id"], str) or not cell["cell_id"]:
            raise ManifestError("cell_id must be non-empty")
        cell_ids.append(cell["cell_id"])
    if len(cell_ids) != len(set(cell_ids)):
        raise ManifestError("duplicate cell_id in evaluation_protocol.cells")

    states = protocol["initial_states"]
    if not isinstance(states, list) or not states:
        raise ManifestError("evaluation_protocol.initial_states must be non-empty")
    state_ids = []
    for index, state in enumerate(states):
        state = _require_mapping(state, "evaluation_protocol.initial_states[%d]" % index)
        _require_fields(state, ("initial_state_id", "sha256"), "initial_state")
        digest = _require_sha(state["sha256"], "initial_state.sha256")
        state_id = state["initial_state_id"]
        if not isinstance(state_id, str) or ":" not in state_id:
            raise ManifestError("initial_state_id must be index:sha256")
        prefix, suffix = state_id.split(":", 1)
        if not prefix.isdigit() or suffix != digest:
            raise ManifestError("initial_state_id must be index plus its state SHA-256")
        state_ids.append(state_id)
    if len(state_ids) != len(set(state_ids)):
        raise ManifestError("duplicate initial_state_id in evaluation_protocol.initial_states")

    seeds = protocol["evaluation_seeds"]
    if not isinstance(seeds, list) or not seeds or any(
        not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds
    ):
        raise ManifestError("evaluation_protocol.evaluation_seeds must be integer IDs")
    if len(seeds) != len(set(seeds)):
        raise ManifestError("duplicate evaluation seed")

    for key, value in protocol.items():
        if key.endswith("_path") and value:
            sibling = key[:-5] + "_sha256"
            if sibling not in protocol:
                raise ManifestError("unhashed protocol path: evaluation_protocol.%s" % key)
    return copy.deepcopy(dict(protocol))


def validate_policy_pipeline(pipeline: Mapping[str, Any]) -> Dict[str, Any]:
    pipeline = _require_mapping(pipeline, "policy_pipeline")
    _require_fields(pipeline, POLICY_REQUIRED, "policy_pipeline")
    for field in (
        "checkpoint_sha256",
        "processor_graph_sha256",
        "image_preprocessing_sha256",
        "action_normalization_sha256",
        "action_unnormalization_sha256",
        "loader_sha256",
    ):
        _require_sha(pipeline[field], "policy_pipeline.%s" % field)
    if not isinstance(pipeline["loader_version"], str) or not pipeline["loader_version"]:
        raise ManifestError("policy_pipeline.loader_version must be non-empty")
    members = pipeline["checkpoint_members"]
    if not isinstance(members, list) or not members:
        raise ManifestError("policy_pipeline.checkpoint_members must be non-empty")
    member_paths = []
    for index, member in enumerate(members):
        member = _require_mapping(member, "checkpoint_members[%d]" % index)
        _require_fields(member, ("path", "sha256"), "checkpoint member")
        if not isinstance(member["path"], str) or not member["path"]:
            raise ManifestError("checkpoint member path must be non-empty")
        _require_sha(member["sha256"], "checkpoint member sha256")
        member_paths.append(member["path"])
    if len(member_paths) != len(set(member_paths)):
        raise ManifestError("duplicate checkpoint member path")

    interpolated = pipeline["interpolated_statistics"]
    if not isinstance(interpolated, list):
        raise ManifestError("policy_pipeline.interpolated_statistics must be a list")
    active_ft_only = set(pipeline.get("active_ft_only_processor_keys", []))
    undeclared = active_ft_only - _declared_stat_names(pipeline)
    if undeclared:
        raise ManifestError(
            "active FT-only processor keys lack a manifest declaration: %s"
            % ", ".join(sorted(undeclared))
        )
    for key, value in pipeline.items():
        if key.endswith("_path") and value:
            sibling = key[:-5] + "_sha256"
            if sibling not in pipeline:
                raise ManifestError("unhashed pipeline path: policy_pipeline.%s" % key)
    return copy.deepcopy(dict(pipeline))


def evaluation_protocol_hash(protocol: Mapping[str, Any]) -> str:
    """Hash exactly the components that must be equal for a contrast."""

    return _hash_json(validate_evaluation_protocol(protocol))


def policy_pipeline_hash(pipeline: Mapping[str, Any]) -> str:
    """Hash the complete loaded checkpoint plus pre/postprocessor pipeline."""

    return _hash_json(validate_policy_pipeline(pipeline))


def run_hash(
    evaluation_protocol_sha256: str,
    policy_pipeline_sha256: str,
    training_provenance: Mapping[str, Any],
    campaign_id: str = "",
    run_provenance: Optional[Mapping[str, Any]] = None,
) -> str:
    _require_sha(evaluation_protocol_sha256, "evaluation_protocol_sha256")
    _require_sha(policy_pipeline_sha256, "policy_pipeline_sha256")
    _require_mapping(training_provenance, "training_provenance")
    payload = {
        "campaign_id": campaign_id,
        "evaluation_protocol_sha256": evaluation_protocol_sha256,
        "policy_pipeline_sha256": policy_pipeline_sha256,
        "training_provenance": copy.deepcopy(dict(training_provenance)),
        "run_provenance": copy.deepcopy(dict(run_provenance or {})),
    }
    return _hash_json(payload)


run_sha256 = run_hash


def seal_manifest_v2(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    data = copy.deepcopy(dict(_require_mapping(manifest, "manifest")))
    if data.get("schema_version") != MANIFEST_SCHEMA_V2:
        raise ManifestError("unknown manifest schema: %r" % data.get("schema_version"))
    _require_fields(
        data,
        ("campaign_id", "evaluation_protocol", "policy_pipeline", "training_provenance"),
        "manifest",
    )
    if not isinstance(data["campaign_id"], str) or not data["campaign_id"]:
        raise ManifestError("campaign_id must be non-empty")
    evaluation_sha = evaluation_protocol_hash(data["evaluation_protocol"])
    pipeline_sha = policy_pipeline_hash(data["policy_pipeline"])
    complete_sha = run_hash(
        evaluation_sha,
        pipeline_sha,
        data["training_provenance"],
        data["campaign_id"],
        data.get("run_provenance"),
    )
    data["hashes"] = {
        "evaluation_protocol_sha256": evaluation_sha,
        "policy_pipeline_sha256": pipeline_sha,
        "run_sha256": complete_sha,
    }
    return data


def validate_manifest_v2(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    data = copy.deepcopy(dict(_require_mapping(manifest, "manifest")))
    if data.get("schema_version") != MANIFEST_SCHEMA_V2:
        raise ManifestError("unknown manifest schema: %r" % data.get("schema_version"))
    if "hashes" not in data:
        raise ManifestError("manifest missing fields: hashes")
    supplied = _require_mapping(data["hashes"], "manifest.hashes")
    _require_fields(supplied, HASH_FIELDS, "manifest.hashes")
    expected = seal_manifest_v2({key: value for key, value in data.items() if key != "hashes"})
    for field in HASH_FIELDS:
        _require_sha(supplied[field], "manifest.hashes.%s" % field)
        if supplied[field] != expected["hashes"][field]:
            raise ManifestIntegrityError(
                "manifest component digest mismatch for %s" % field
            )
    return data


def detached_path_for(path: Path) -> Path:
    path = Path(path)
    return path.with_suffix(".sha256")


def _parse_detached(path: Path, artifact_name: str) -> str:
    if not path.is_file():
        raise ManifestIntegrityError("missing detached SHA-256: %s" % path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1:
        raise ManifestIntegrityError("detached SHA-256 must contain exactly one line")
    parts = lines[0].split()
    if not parts:
        raise ManifestIntegrityError("empty detached SHA-256")
    digest = parts[0]
    _require_sha(digest, "detached SHA-256")
    if len(parts) > 1 and parts[-1].lstrip("*") != artifact_name:
        raise ManifestIntegrityError("detached SHA-256 names the wrong artifact")
    return digest


def _atomic_write(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".%s." % path.name, dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, str(path))
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_manifest_v2(
    path: Path,
    manifest: Mapping[str, Any],
    detached_path: Optional[Path] = None,
) -> "LoadedManifest":
    path = Path(path)
    sealed = seal_manifest_v2(manifest)
    body = canonical_json_bytes(sealed)
    digest = sha256_bytes(body)
    sidecar = Path(detached_path) if detached_path is not None else detached_path_for(path)
    _atomic_write(path, body)
    _atomic_write(sidecar, ("%s  %s\n" % (digest, path.name)).encode("ascii"))
    return LoadedManifest(sealed, digest, path, sidecar)


@dataclass(frozen=True)
class LoadedManifest(Mapping[str, Any]):
    """A validated manifest that is both mapping-like and tuple-unpackable.

    ``loaded.data`` is the manifest object and ``loaded.detached_sha256`` is
    the artifact digest.  Mapping methods proxy to ``data``.  ``unpack()`` is
    supplied for callers that prefer an explicit pair.
    """

    data: Mapping[str, Any]
    detached_sha256: str
    path: Path
    detached_path: Path

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def unpack(self) -> Tuple[Mapping[str, Any], str]:
        return self.data, self.detached_sha256


def load_manifest_v2(
    path: Path,
    detached_path: Optional[Path] = None,
) -> LoadedManifest:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = path.read_bytes()
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestError("invalid manifest JSON: %s" % error) from error
    canonical = canonical_json_bytes(parsed)
    if raw != canonical:
        raise NoncanonicalJSONError("manifest JSON is not in canonical byte form")
    data = validate_manifest_v2(parsed)
    sidecar = Path(detached_path) if detached_path is not None else detached_path_for(path)
    detached = _parse_detached(sidecar, path.name)
    actual = sha256_bytes(raw)
    if detached != actual:
        raise ManifestIntegrityError(
            "detached SHA-256 mismatch: expected %s, found %s" % (detached, actual)
        )
    return LoadedManifest(data, detached, path, sidecar)


def manifest_data(value: Any) -> Mapping[str, Any]:
    if isinstance(value, LoadedManifest):
        return value.data
    return _require_mapping(value, "manifest")


__all__ = [
    "EVALUATION_REQUIRED",
    "HASH_FIELDS",
    "LoadedManifest",
    "MANIFEST_SCHEMA_V2",
    "ManifestError",
    "ManifestIntegrityError",
    "NoncanonicalJSONError",
    "POLICY_REQUIRED",
    "canonical_json_bytes",
    "detached_path_for",
    "evaluation_protocol_hash",
    "load_manifest_v2",
    "manifest_data",
    "policy_pipeline_hash",
    "run_hash",
    "run_sha256",
    "seal_manifest_v2",
    "sha256_bytes",
    "sha256_file",
    "validate_manifest_v2",
    "write_manifest_v2",
]
