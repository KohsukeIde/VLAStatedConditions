#!/usr/bin/env python3
"""Generate the reference-reached cell masks as a hashed input artifact.

The masks are derived from the raw reference outcomes and written as
`REFERENCE_MASKS.v1.json` plus a detached SHA-256; every analysis that needs them loads the
artifact through `load_reference_masks`, which refuses a file whose bytes do not match the
detached digest. Nothing here is a literal: a rerun derives the masks from its own rows.

The rule: a cell is reference-reached when the mean success of the independent VLA-JEPA
reference over the three registered evaluation seeds is at least 0.75. With 20 episodes per
seed this is the pooled rate over 60 trials, and it is evaluated in integer arithmetic
(4 * successes >= 3 * trials) because a cell can sit exactly on the boundary (15/20 on every
seed). The stricter Wilson rule of the certification table is a different, separately declared
rule and is not applied here.

Sources (all under --results-dir):

* task 0: `seed_vjepa_results.txt` (policy=vjepa, seeds 0-2, six cells);
* task 5: `mt5_t5_results.txt` rows with policy=vlajepa_official_ckpt;
* task 8: `mt5_t8_results.txt` rows with policy=vlajepa_official_ckpt;
* cross-check for tasks 5/8: the episode-level rows of campaign `mt5` in
  `episodes_final_20260830.csv`, which must reproduce every seed/cell count;
  task 0 has no episode-level rows at seeds 0-2 (the `seedexp` campaign holds
  seeds 3-9), and the artifact says so;
* consistency check, when present: `multitask_certification.json` must report
  the same number of VLA-JEPA-witnessed cells per task.

Optionally, --expected-masks names a JSON file {task: [[dx, dy], ...]}; the generator then
refuses to write unless the derived masks equal it. That is a comparison against a previous
derivation, not the source of the masks, and it is off by default.

Usage:
    build_reference_masks.py --results-dir results
    build_reference_masks.py --results-dir results --out results/REFERENCE_MASKS.v1.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parent))

from protocol_conformance import (  # noqa: E402
    BENCH_CELL_ID,
    CELL_OFFSETS,
    REGISTERED_CELLS,
    cell_id_for,
    format_offset,
)

REFERENCE_MASKS_SCHEMA = "libero_object_support.reference_masks.v1"
DEFAULT_ARTIFACT = Path("results") / "REFERENCE_MASKS.v1.json"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

THRESHOLD = 0.75
THRESHOLD_NUMERATOR, THRESHOLD_DENOMINATOR = 3, 4
REGISTERED_SEEDS = (0, 1, 2)
EPISODES_PER_CELL = 20
TASKS = (0, 5, 8)
SUITE = "libero_object"

REFERENCE_POLICY = {
    "name": "VLA-JEPA",
    "raw_labels": {"seed_results": "vjepa", "multitask_results": "vlajepa_official_ckpt"},
    "checkpoint_sha256": None,
    "processor_sha256": None,
    "identity_source": (
        "raw-result policy label; the reference campaigns did not hash "
        "the checkpoint bytes, so no checkpoint/processor digest exists for them"
    ),
}

REFERENCE_SOURCES: Dict[int, Dict[str, Any]] = {
    0: {"file": "seed_vjepa_results.txt", "format": "seed", "policy_label": "vjepa"},
    5: {"file": "mt5_t5_results.txt", "format": "multitask", "policy_label": "vlajepa_official_ckpt"},
    8: {"file": "mt5_t8_results.txt", "format": "multitask", "policy_label": "vlajepa_official_ckpt"},
}
EPISODE_CROSSCHECK = {
    "file": "episodes_final_20260830.csv",
    "campaign": "mt5",
    "policy_by_task": {5: "t5_vlajepa_official_ckpt", 8: "t8_vlajepa_official_ckpt"},
}
CERTIFICATION_TABLE = "multitask_certification.json"

_SEED_ROW_RE = re.compile(
    r"^policy=(?P<policy>\S+)\s+seed=(?P<seed>-?\d+)\s+"
    r"dx=(?P<dx>[-+\d.]+)\s+dy=(?P<dy>[-+\d.]+)\s*\|\s*"
    r"success=(?P<success>[^|]*)\|\s*exit=(?P<exit>-?\d+)\s*$"
)
_MULTITASK_ROW_RE = re.compile(
    r"^task=(?P<task>\d+)\s+policy=(?P<policy>\S+)\s+seed=(?P<seed>-?\d+)\s+"
    r"dx=(?P<dx>[-+\d.]+)\s+dy=(?P<dy>[-+\d.]+)\s*\|\s*"
    r"success=(?P<success>[^|]*)\|\s*exit=(?P<exit>-?\d+)\s*$"
)


class ReferenceMaskError(ValueError):
    """The raw reference outcomes are incomplete or violate the protocol."""


class ReferenceMaskIntegrityError(ReferenceMaskError):
    """The artifact bytes do not match their detached SHA-256."""


# ---------------------------------------------------------------------------
# Loading (written first; this is the API the aggregators depend on)
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detached_path_for(artifact: Path) -> Path:
    return Path(artifact).with_suffix(".sha256")


def read_detached_sha256(path: Path, artifact_name: Optional[str] = None) -> str:
    path = Path(path)
    if not path.is_file():
        raise ReferenceMaskIntegrityError("missing detached SHA-256: %s" % path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1 or not lines[0].split():
        raise ReferenceMaskIntegrityError("detached SHA-256 must contain exactly one line")
    parts = lines[0].split()
    digest = parts[0].lower()
    if not SHA256_RE.fullmatch(digest):
        raise ReferenceMaskIntegrityError("detached SHA-256 is not a hex digest")
    if artifact_name is not None and len(parts) > 1 and parts[-1].lstrip("*") != artifact_name:
        raise ReferenceMaskIntegrityError("detached SHA-256 names the wrong artifact")
    return digest


def _resolve_expected(
    artifact: Path,
    detached: Optional[Union[str, Path]],
    expected_sha: Optional[str],
) -> Tuple[str, str]:
    """(digest, source) for the digest an artifact must match."""

    if expected_sha is not None:
        digest = str(expected_sha).strip().lower()
        if not SHA256_RE.fullmatch(digest):
            raise ReferenceMaskIntegrityError("expected_sha is not a SHA-256 hex digest")
        return digest, "expected_sha"
    if detached is not None:
        text = str(detached).strip()
        if SHA256_RE.fullmatch(text.lower()) and not Path(text).exists():
            return text.lower(), "expected_sha"
        return read_detached_sha256(Path(detached), Path(artifact).name), str(detached)
    sidecar = detached_path_for(artifact)
    return read_detached_sha256(sidecar, Path(artifact).name), str(sidecar)


def load_reference_masks(
    path: Path,
    detached: Optional[Union[str, Path]] = None,
    expected_sha: Optional[str] = None,
) -> Dict[str, Any]:
    """Load and integrity-check the artifact; return the payload mapping.

    ``detached`` may be the path of the `.sha256` sidecar or a hex digest;
    ``expected_sha`` is the keyword form of the digest.  With neither, the
    sibling `<stem>.sha256` is required.  There is no unverified load.
    """

    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    raw = artifact.read_bytes()
    expected, _source = _resolve_expected(artifact, detached, expected_sha)
    actual = sha256_bytes(raw)
    if actual != expected:
        raise ReferenceMaskIntegrityError(
            "reference-mask artifact %s: sha256 %s != expected %s" % (artifact, actual, expected)
        )
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReferenceMaskError("invalid reference-mask JSON: %s" % error) from error
    if not isinstance(payload, dict):
        raise ReferenceMaskError("reference-mask artifact must be a JSON object")
    if payload.get("schema") != REFERENCE_MASKS_SCHEMA:
        raise ReferenceMaskError("unknown reference-mask schema: %r" % payload.get("schema"))
    if "threshold" not in payload or "tasks" not in payload:
        raise ReferenceMaskError("reference-mask artifact lacks threshold/tasks")
    return payload


def artifact_sha256(path: Path, detached: Optional[Union[str, Path]] = None) -> str:
    """The verified digest of an artifact (what rows record as reference_mask_sha256)."""

    artifact = Path(path)
    expected, _source = _resolve_expected(artifact, detached, None)
    actual = sha256_file(artifact)
    if actual != expected:
        raise ReferenceMaskIntegrityError(
            "reference-mask artifact %s: sha256 %s != expected %s" % (artifact, actual, expected)
        )
    return actual


def _cell_offsets(cell_id: str, entry: Mapping[str, Any]) -> Tuple[str, str]:
    if "dx" in entry and "dy" in entry:
        return format_offset(entry["dx"]), format_offset(entry["dy"])
    if cell_id in CELL_OFFSETS:
        return CELL_OFFSETS[cell_id]
    raise ReferenceMaskError("cell %s carries no offsets and is not a registered cell" % cell_id)


def reference_masks_by_task(payload: Mapping[str, Any]) -> Dict[int, List[Tuple[str, str]]]:
    """{task_id -> [(dx, dy), ...]} of passing off-support cells, registered order first."""

    registered_order = [cid for cid, _dx, _dy in REGISTERED_CELLS]
    masks: Dict[int, List[Tuple[str, str]]] = {}
    for task_key, task_entry in payload.get("tasks", {}).items():
        cells = task_entry.get("cells", {})
        ordered = sorted(
            cells.items(),
            key=lambda item: (
                registered_order.index(item[0]) if item[0] in registered_order else len(registered_order),
                item[0],
            ),
        )
        mask: List[Tuple[str, str]] = []
        for cell_id, entry in ordered:
            if not entry.get("pass"):
                continue
            dx, dy = _cell_offsets(cell_id, entry)
            if cell_id == BENCH_CELL_ID or (dx == "0" and dy == "0"):
                continue
            mask.append((dx, dy))
        masks[int(task_key)] = mask
    return masks


def load_reference_mask_cells(
    path: Path,
    detached: Optional[Union[str, Path]] = None,
    expected_sha: Optional[str] = None,
) -> Tuple[Dict[int, List[Tuple[str, str]]], str]:
    """Convenience for aggregators: (masks_by_task, verified artifact sha256)."""

    payload = load_reference_masks(path, detached, expected_sha)
    return reference_masks_by_task(payload), sha256_file(Path(path))


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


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


def artifact_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def write_reference_masks(
    payload: Mapping[str, Any],
    artifact: Path,
    detached: Optional[Path] = None,
) -> str:
    """Write the artifact and its detached digest; return the digest."""

    artifact = Path(artifact)
    if payload.get("schema") != REFERENCE_MASKS_SCHEMA:
        raise ReferenceMaskError("refusing to write a payload with schema %r" % payload.get("schema"))
    body = artifact_bytes(payload)
    digest = sha256_bytes(body)
    sidecar = Path(detached) if detached is not None else detached_path_for(artifact)
    _atomic_write(artifact, body)
    _atomic_write(sidecar, ("%s  %s\n" % (digest, artifact.name)).encode("ascii"))
    return digest


# ---------------------------------------------------------------------------
# Raw-outcome parsing
# ---------------------------------------------------------------------------


def _parse_rate(text: str, location: str) -> float:
    try:
        rate = float(text.strip())
    except ValueError as error:
        raise ReferenceMaskError("%s: unparseable success %r" % (location, text)) from error
    if not 0.0 <= rate <= 1.0:
        raise ReferenceMaskError("%s: success %r outside [0, 1]" % (location, rate))
    return rate


def parse_summary_rows(path: Path, fmt: str, *, expected_task: int) -> List[Dict[str, Any]]:
    """Rows of a `policy= seed= dx= dy= | success= | exit=` summary file."""

    pattern = _SEED_ROW_RE if fmt == "seed" else _MULTITASK_ROW_RE
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        match = pattern.fullmatch(stripped)
        if match is None:
            raise ReferenceMaskError("%s:%d: unrecognised row %r" % (path.name, number, stripped))
        task = int(match.group("task")) if fmt == "multitask" else expected_task
        if task != expected_task:
            raise ReferenceMaskError("%s:%d: task %d, expected %d" % (path.name, number, task, expected_task))
        rows.append(
            {
                "line": number,
                "task": task,
                "policy": match.group("policy"),
                "seed": int(match.group("seed")),
                "dx": format_offset(match.group("dx")),
                "dy": format_offset(match.group("dy")),
                "success_rate": _parse_rate(match.group("success"), "%s:%d" % (path.name, number)),
                "exit_code": int(match.group("exit")),
            }
        )
    return rows


def successes_from_rate(rate: float, trials: int, location: str) -> int:
    scaled = rate * trials
    successes = int(round(scaled))
    if abs(scaled - successes) > 1e-6:
        raise ReferenceMaskError(
            "%s: success %.6f is not a multiple of 1/%d" % (location, rate, trials)
        )
    return successes


def reference_counts(
    rows: Iterable[Mapping[str, Any]],
    *,
    policy_label: str,
    seeds: Sequence[int] = REGISTERED_SEEDS,
    episodes_per_cell: int = EPISODES_PER_CELL,
    source_name: str = "",
) -> "OrderedDict[str, Dict[str, Any]]":
    """Per registered cell: seed-wise successes/trials of the reference policy."""

    wanted = {(dx, dy): cid for cid, dx, dy in REGISTERED_CELLS}
    counts: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    for cid, dx, dy in REGISTERED_CELLS:
        counts[cid] = {
            "dx": dx,
            "dy": dy,
            "seed_successes": OrderedDict(),
            "seed_trials": OrderedDict(),
            "source_lines": [],
        }
    rejected = []
    for row in rows:
        if row["policy"] != policy_label:
            continue
        key = (row["dx"], row["dy"])
        if key not in wanted or row["seed"] not in seeds:
            continue
        location = "%s:%d" % (source_name, row["line"])
        if row["exit_code"] != 0:
            rejected.append({"line": row["line"], "exit_code": row["exit_code"]})
            continue
        entry = counts[wanted[key]]
        seed_key = str(row["seed"])
        if seed_key in entry["seed_successes"]:
            raise ReferenceMaskError("%s: duplicate (seed %d, cell %s)" % (location, row["seed"], key))
        entry["seed_successes"][seed_key] = successes_from_rate(row["success_rate"], episodes_per_cell, location)
        entry["seed_trials"][seed_key] = episodes_per_cell
        entry["source_lines"].append(row["line"])
    for cid, entry in counts.items():
        missing = [s for s in seeds if str(s) not in entry["seed_successes"]]
        if missing:
            raise ReferenceMaskError(
                "%s: cell %s lacks accepted rows for seeds %s (rejected: %s)"
                % (source_name, cid, missing, rejected)
            )
        entry["seed_successes"] = OrderedDict(sorted(entry["seed_successes"].items(), key=lambda kv: int(kv[0])))
        entry["seed_trials"] = OrderedDict(sorted(entry["seed_trials"].items(), key=lambda kv: int(kv[0])))
        entry["rejected_rows"] = rejected
    return counts


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


def apply_rule(seed_successes: Mapping[str, int], seed_trials: Mapping[str, int]) -> Dict[str, Any]:
    """The rule in exact arithmetic: mean over seeds >= 3/4.

    With equal trials per seed the seed-mean equals the pooled rate; the
    function checks that equality holds so the two readings never diverge.
    """

    trials = [int(seed_trials[s]) for s in seed_successes]
    if len(set(trials)) != 1:
        raise ReferenceMaskError("unequal trials across seeds: %s" % trials)
    successes = int(sum(int(v) for v in seed_successes.values()))
    total = int(sum(trials))
    passed = THRESHOLD_DENOMINATOR * successes >= THRESHOLD_NUMERATOR * total
    return {
        "successes": successes,
        "trials": total,
        "pooled_rate": successes / total,
        "seed_means": [int(seed_successes[s]) / int(seed_trials[s]) for s in seed_successes],
        "threshold": THRESHOLD,
        "threshold_fraction": "%d/%d" % (THRESHOLD_NUMERATOR, THRESHOLD_DENOMINATOR),
        "pass": bool(passed),
    }


# ---------------------------------------------------------------------------
# Cross-checks
# ---------------------------------------------------------------------------


def episode_level_counts(csv_path: Path, campaign: str, policy: str) -> Dict[Tuple[str, str, str], Tuple[int, int]]:
    """{(seed, dx, dy) -> (successes, trials)} from an episode CSV."""

    counts: Dict[Tuple[str, str, str], List[int]] = {}
    with Path(csv_path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("campaign") != campaign or row.get("policy") != policy:
                continue
            key = (str(int(row["seed"])), format_offset(row["dx"]), format_offset(row["dy"]))
            bucket = counts.setdefault(key, [0, 0])
            bucket[0] += int(row["success"])
            bucket[1] += 1
    return {key: (v[0], v[1]) for key, v in counts.items()}


def crosscheck_episode_rows(counts: Mapping[str, Mapping[str, Any]], observed: Mapping[Tuple[str, str, str], Tuple[int, int]]) -> Dict[str, Any]:
    compared = 0
    for cid, entry in counts.items():
        for seed, successes in entry["seed_successes"].items():
            key = (seed, entry["dx"], entry["dy"])
            if key not in observed:
                raise ReferenceMaskError("episode rows lack seed %s cell %s" % (seed, cid))
            got_successes, got_trials = observed[key]
            if got_trials != entry["seed_trials"][seed] or got_successes != successes:
                raise ReferenceMaskError(
                    "episode rows disagree with the summary at seed %s cell %s: %d/%d vs %d/%d"
                    % (seed, cid, got_successes, got_trials, successes, entry["seed_trials"][seed])
                )
            compared += 1
    return {"status": "match", "seed_cells_compared": compared}


def crosscheck_certification_table(path: Path, task: int, mask_size: int) -> Dict[str, Any]:
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    entry = table.get("tasks", {}).get(str(task))
    if entry is None:
        raise ReferenceMaskError("%s has no task %d" % (path.name, task))
    sizes = set()
    for policy_entry in entry.get("policies", {}).values():
        witness = policy_entry.get("certified_fields", {}).get("vlajepa_witness")
        if witness is not None and "cells" in witness:
            sizes.add(int(witness["cells"]))
    if sizes != {mask_size}:
        raise ReferenceMaskError(
            "%s reports %s VLA-JEPA-witnessed cells for task %d, generator derived %d"
            % (path.name, sorted(sizes), task, mask_size)
        )
    return {"status": "match", "witnessed_cells": mask_size}


# ---------------------------------------------------------------------------
# Payload assembly
# ---------------------------------------------------------------------------


def build_task_entry(results_dir: Path, task: int, *, episode_crosscheck: bool = True) -> Tuple[Dict[str, Any], Dict[str, str]]:
    source = REFERENCE_SOURCES[task]
    path = Path(results_dir) / source["file"]
    if not path.is_file():
        raise ReferenceMaskError("missing reference outcomes for task %d: %s" % (task, path))
    rows = parse_summary_rows(path, source["format"], expected_task=task)
    counts = reference_counts(rows, policy_label=source["policy_label"], source_name=path.name)
    sources = {source["file"]: sha256_file(path)}

    cells: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    for cid, entry in counts.items():
        verdict = apply_rule(entry["seed_successes"], entry["seed_trials"])
        cells[cid] = OrderedDict(
            [
                ("cell_id", cid),
                ("dx", entry["dx"]),
                ("dy", entry["dy"]),
                ("role", "bench" if cid == BENCH_CELL_ID else "off_support"),
                ("seed_successes", dict(entry["seed_successes"])),
                ("seed_trials", dict(entry["seed_trials"])),
                ("successes", verdict["successes"]),
                ("trials", verdict["trials"]),
                ("pooled_rate", verdict["pooled_rate"]),
                ("seed_means", verdict["seed_means"]),
                ("threshold", verdict["threshold"]),
                ("threshold_fraction", verdict["threshold_fraction"]),
                ("pass", verdict["pass"]),
                ("in_mask", bool(verdict["pass"] and cid != BENCH_CELL_ID)),
                ("source_lines", entry["source_lines"]),
            ]
        )
    mask = [(c["dx"], c["dy"]) for c in cells.values() if c["in_mask"]]
    mask_ids = [cid for cid, c in cells.items() if c["in_mask"]]

    crosschecks: Dict[str, Any] = {}
    if task in EPISODE_CROSSCHECK["policy_by_task"]:
        csv_path = Path(results_dir) / EPISODE_CROSSCHECK["file"]
        if episode_crosscheck:
            if not csv_path.is_file():
                raise ReferenceMaskError("episode cross-check file missing: %s" % csv_path)
            observed = episode_level_counts(
                csv_path, EPISODE_CROSSCHECK["campaign"], EPISODE_CROSSCHECK["policy_by_task"][task]
            )
            crosschecks["episode_rows"] = dict(
                crosscheck_episode_rows(counts, observed),
                file=EPISODE_CROSSCHECK["file"],
                campaign=EPISODE_CROSSCHECK["campaign"],
                policy=EPISODE_CROSSCHECK["policy_by_task"][task],
            )
            sources[EPISODE_CROSSCHECK["file"]] = sha256_file(csv_path)
        else:
            crosschecks["episode_rows"] = {"status": "skipped_by_flag"}
    else:
        crosschecks["episode_rows"] = {
            "status": "unavailable",
            "reason": (
                "no episode-level rows exist for the task-0 reference at the registered "
                "seeds 0-2; the seedexp campaign holds seeds 3-9 only"
            ),
        }
    cert_path = Path(results_dir) / CERTIFICATION_TABLE
    if cert_path.is_file():
        crosschecks["certification_table"] = dict(
            crosscheck_certification_table(cert_path, task, len(mask)), file=CERTIFICATION_TABLE
        )
        sources[CERTIFICATION_TABLE] = sha256_file(cert_path)
    else:
        crosschecks["certification_table"] = {"status": "unavailable", "reason": "file missing"}

    entry = OrderedDict(
        [
            ("suite", SUITE),
            ("task_id", task),
            ("source", OrderedDict([("file", source["file"]), ("sha256", sources[source["file"]]), ("format", source["format"]), ("policy_label", source["policy_label"])])),
            ("registered_seeds", list(REGISTERED_SEEDS)),
            ("episodes_per_cell", EPISODES_PER_CELL),
            ("cells", cells),
            ("mask", [list(m) for m in mask]),
            ("mask_cell_ids", mask_ids),
            ("mask_size", len(mask)),
            ("crosschecks", crosschecks),
        ]
    )
    return entry, sources


def build_payload(
    results_dir: Path,
    *,
    tasks: Sequence[int] = TASKS,
    command: Sequence[str] = (),
    episode_crosscheck: bool = True,
    expected_masks: Optional[Mapping[int, Sequence[Tuple[str, str]]]] = None,
    expected_source: str = "",
) -> Dict[str, Any]:
    generator = Path(__file__).resolve()
    task_entries: "OrderedDict[str, Any]" = OrderedDict()
    sources: Dict[str, str] = {}
    for task in tasks:
        entry, task_sources = build_task_entry(results_dir, task, episode_crosscheck=episode_crosscheck)
        task_entries[str(task)] = entry
        sources.update(task_sources)

    comparison: Dict[str, Any] = {"checked": expected_masks is not None, "tasks": {}}
    if expected_masks is not None:
        for task in tasks:
            expected = [list(c) for c in expected_masks.get(task, ())]
            derived = task_entries[str(task)]["mask"]
            comparison["tasks"][str(task)] = {"expected": expected, "derived": derived, "match": expected == derived}
            if expected != derived:
                raise ReferenceMaskError(
                    "task %d: derived mask %s != expected mask %s" % (task, derived, expected)
                )
        comparison["source"] = expected_source

    return OrderedDict(
        [
            ("schema", REFERENCE_MASKS_SCHEMA),
            ("title", "reference-reached cell masks (three-seed mean success at least 0.75)"),
            ("rule", OrderedDict([
                ("statement", "cell reference-reached iff mean VLA-JEPA success over the three registered evaluation seeds >= 0.75"),
                ("arithmetic", "%d*successes >= %d*trials over the pooled 60 outcomes; identical to the seed-mean because every seed has 20 trials" % (THRESHOLD_DENOMINATOR, THRESHOLD_NUMERATOR)),
                ("not_this_rule", "the Phase-2 Wilson lower-bound certification is declared separately and does not apply here"),
                ("benchmark_cell", "evaluated and reported but never part of a mask"),
            ])),
            ("threshold", THRESHOLD),
            ("threshold_fraction", "%d/%d" % (THRESHOLD_NUMERATOR, THRESHOLD_DENOMINATOR)),
            ("registered_cells", [OrderedDict([("cell_id", cid), ("dx", dx), ("dy", dy), ("role", "bench" if cid == BENCH_CELL_ID else "off_support")]) for cid, dx, dy in REGISTERED_CELLS]),
            ("registered_seeds", list(REGISTERED_SEEDS)),
            ("episodes_per_cell", EPISODES_PER_CELL),
            ("reference_policy", REFERENCE_POLICY),
            ("tasks", task_entries),
            ("expected_mask_check", comparison),
            ("sources", OrderedDict(sorted(sources.items()))),
            ("generator", OrderedDict([
                ("path", generator.name),
                ("sha256", sha256_file(generator)),
                ("command", " ".join([generator.name] + [str(c) for c in command])),
            ])),
        ]
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=None, help="artifact path (default <results-dir>/REFERENCE_MASKS.v1.json)")
    parser.add_argument("--no-episode-crosscheck", action="store_true", help="skip the episode-level cross-check (recorded in the artifact)")
    parser.add_argument("--expected-masks", type=Path, default=None,
                        help="JSON {task: [[dx, dy], ...]} the derived masks must equal (a comparison, off by default)")
    args = parser.parse_args(argv)
    argv_list = list(sys.argv[1:] if argv is None else argv)

    out = args.out if args.out is not None else args.results_dir / DEFAULT_ARTIFACT.name
    expected = None
    if args.expected_masks is not None:
        expected = {int(task): [tuple(cell) for cell in cells]
                    for task, cells in json.loads(args.expected_masks.read_text()).items()}
    try:
        payload = build_payload(
            args.results_dir,
            command=argv_list,
            episode_crosscheck=not args.no_episode_crosscheck,
            expected_masks=expected,
            expected_source=str(args.expected_masks) if expected is not None else "",
        )
    except ReferenceMaskError as error:
        print("reference masks NOT written: %s" % error, file=sys.stderr)
        return 1
    digest = write_reference_masks(payload, out)
    loaded = load_reference_masks(out)
    masks = reference_masks_by_task(loaded)
    print("wrote %s (sha256 %s)" % (out, digest))
    for task, cells in sorted(masks.items()):
        print("  task %d: %d cells %s" % (task, len(cells), cells))
    return 0


__all__ = [
    "EPISODES_PER_CELL",
    "REFERENCE_MASKS_SCHEMA",
    "REGISTERED_SEEDS",
    "ReferenceMaskError",
    "ReferenceMaskIntegrityError",
    "THRESHOLD",
    "apply_rule",
    "artifact_sha256",
    "build_payload",
    "detached_path_for",
    "load_reference_mask_cells",
    "load_reference_masks",
    "read_detached_sha256",
    "reference_masks_by_task",
    "write_reference_masks",
]


if __name__ == "__main__":
    sys.exit(main())
