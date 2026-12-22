#!/usr/bin/env python3
"""Assert that campaigns being subtracted from each other were measured alike.

On 2026-08-30 the two Phase-2 control arms were found to have been evaluated at
`RS_IDX=0` while the base they are subtracted from ran at `RS_IDX=10`. Every
`delta = field(remedy) - field(base)` was therefore a difference across two
different initial-state sets. Nothing detected it for ten days, and not because
the information was missing: `results_<TAG>/MANIFEST.json` had recorded `rs_idx`
from the start. It was never compared.

So this is the comparison, as a check that runs before a contrast is computed
rather than as something a reader is expected to notice. A contrast over
campaigns that disagree on any evaluation-protocol field is not a contrast, and
the right behaviour is to refuse it.

Three kinds of manifest field are distinguished:

* evaluation-protocol fields (suite, task, shift index, cells, seeds, episodes,
  action horizon, episode horizon, environment lock, state bank, initial
  states, success evaluator): these MUST agree, always;
* policy-pipeline fields (checkpoint, processor graph, normalisation, loader):
  these normally DIFFER between the arms of a contrast, but every difference
  has to be declared by the caller through `allowed_policy_differences`; an
  undeclared difference is a hard failure, exactly like a protocol mismatch;
* provenance fields (training seed, data subset, run hash): never compared.

Two manifest layouts are read:

* v2 manifests (`schema_version = libero_object_support.protocol_manifest.v2`, see
  `protocol_manifest.py`), which carry every field above; and
* legacy `MANIFEST.json` files written by the 2026-07/08 campaigns, which carry
  only suite, task_id, rs_idx, cells, seeds, episodes_per_cell, n_action_steps
  and the policy path strings.  Fields a legacy manifest cannot attest are
  listed in the report as `unverified_fields`; a group that mixes a legacy
  manifest with a v2 manifest fails on those fields (kind `unattested`) because
  the legacy side cannot vouch for them.

Manifests are found either as `<root>/results_<tag>/MANIFEST.json` (cluster
layout) or `<root>/manifests/<tag>.json` (local copy, 111 files as of
2026-09-02); `<root>/results/manifests/<tag>.json` and `<root>/<tag>.json` are
also tried so a project root or the manifests directory itself can be given.

Design blocks (2026-09-02 finding): a result root can hold rows from more than
one submission, e.g. the canonical design (evaluation seeds 0-2 on the six
registered cells) and a later benchmark top-up (seeds 3-9 on the bench cell
only), and the later submission overwrote `MANIFEST.json`.  A manifest
reconstructed by `reconstruct_manifests.py` carries `design_blocks`, one entry
per submission; a manifest without the field is one implicit block covering
its whole seeds x cells design.  `compare(..., design_block="canonical")`
projects every campaign onto the named block before comparing `cells`,
`evaluation_seeds` and `episodes_per_cell`, fails a campaign that lacks the
block (kind `design_block_missing`), and every report lists the block
inventory per campaign plus `design_block_differences` (blocks some campaigns
carry and others do not), so a top-up is declared, never silently absorbed by
narrowing the compared fields.

There is no silent bypass.  `require_conformance` raises `ConformanceError`
(a `ValueError`) carrying the structured report.  `conformance_report` returns
the same report without raising, for audits.  `noncanonical_report` is the
only debug entry point: whatever it returns is stamped
`canonicality = NONCANONICAL` and `provenance_status = NONCANONICAL`, which the
analysis bundle refuses, so an aggregator that uses it cannot produce a
publishable table by accident.

Usage:
    protocol_conformance.py --results-root DIR --group r3rep_t0_h5 r3frz10_t0_h5 ...
    protocol_conformance.py --results-root DIR --audit            # report every mismatch

Exit 0 = conformant. Exit 1 = a group disagrees. Exit 2 = a manifest is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parent))

from protocol_manifest import (  # noqa: E402
    MANIFEST_SCHEMA_V2,
    POLICY_REQUIRED,
    canonical_json_bytes,
    evaluation_protocol_hash,
)

REPORT_SCHEMA = "libero_object_support.conformance_report.v1"
CANONICAL = "CANONICAL"
NONCANONICAL = "NONCANONICAL"

# Evaluation-protocol fields.  All of them must agree for a contrast; the first
# seven are what a legacy MANIFEST.json can attest, the rest exist only in v2.
EVALUATION_PROTOCOL_FIELDS = (
    "suite",
    "task_id",
    "rs_idx",
    "cells",
    "evaluation_seeds",
    "episodes_per_cell",
    "n_action_steps",
    "episode_horizon",
    "environment_lock_sha256",
    "state_bank_sha256",
    "initial_states",
    "success_evaluator_sha256",
)
LEGACY_PROTOCOL_FIELDS = EVALUATION_PROTOCOL_FIELDS[:7]
# Backward-compatible name used by the 2026-08-30 callers.
PROTOCOL_FIELDS = EVALUATION_PROTOCOL_FIELDS
LEGACY_FIELD_ALIASES = {"seeds": "evaluation_seeds"}

# Policy-pipeline fields: allowed to differ only when the caller declares it.
POLICY_PIPELINE_FIELDS = tuple(POLICY_REQUIRED) + (
    "active_ft_only_processor_keys",
    "declared_ft_only_processor_keys",
    "policies",
)
# A legacy manifest identifies its policy only by path string.
LEGACY_POLICY_FIELDS = ("policies",)

SCHEMA_V2 = "v2"
SCHEMA_LEGACY = "legacy_v1"
SCHEMA_FOREIGN = "foreign"

# ---------------------------------------------------------------------------
# Cell registry: the six cells of the registered LIBERO-Object protocol, with
# the identifiers used by the v2 manifests and the offset strings used by
# every episode CSV ("0", "0.04", "-0.08").
# ---------------------------------------------------------------------------


def format_offset(value: Any) -> str:
    """Render an offset the way the episode CSVs and eval directories do."""

    number = float(value)
    if number != number:  # NaN
        raise ValueError("offset is not a number: %r" % (value,))
    text = ("%.6f" % number).rstrip("0").rstrip(".")
    if text in ("", "-0"):
        text = "0"
    return text


def cell_id_for(dx: Any, dy: Any) -> str:
    """Deterministic identifier for an offset cell: bench, p004x, m008y, ..."""

    fx, fy = float(format_offset(dx)), float(format_offset(dy))
    if fx == 0.0 and fy == 0.0:
        return "bench"

    def _axis(value: float, axis: str) -> str:
        # Hundredths of a metre, three digits: +0.04 -> p004x, -0.08 -> m008y.
        return "%s%03d%s" % ("m" if value < 0 else "p", int(round(abs(value) * 100)), axis)

    if fy == 0.0:
        return _axis(fx, "x")
    if fx == 0.0:
        return _axis(fy, "y")
    return _axis(fx, "x") + "_" + _axis(fy, "y")


REGISTERED_CELLS: Tuple[Tuple[str, str, str], ...] = tuple(
    (cell_id_for(dx, dy), format_offset(dx), format_offset(dy))
    for dx, dy in ((0.0, 0.0), (0.04, 0.0), (0.08, 0.0), (0.12, 0.0), (-0.08, 0.0), (0.0, -0.08))
)
CELL_OFFSETS: Dict[str, Tuple[str, str]] = {cid: (dx, dy) for cid, dx, dy in REGISTERED_CELLS}
BENCH_CELL_ID = "bench"

# ---------------------------------------------------------------------------
# Design-block registry.  A block is a (seeds x cells) rectangle submitted as
# one job.  The three evaluation shapes used are
# named here, exactly; the name is a function of the shape alone, so a
# manifest cannot label a block "canonical" unless it IS the canonical shape
# (`design_blocks_of` checks):
#
#   canonical    seeds 0-2 x the six registered cells (every campaign)
#   seed_topup   seeds 3-5 x the six registered cells (a fresh-evaluation-seed
#                confirmation of the canonical result)
#   bench_topup  seeds 3-9 x the bench cell (pooled ten-seed benchmark)
# ---------------------------------------------------------------------------

CANONICAL_SEEDS: Tuple[int, ...] = (0, 1, 2)
SEED_TOPUP_SEEDS: Tuple[int, ...] = (3, 4, 5)
BENCH_TOPUP_SEEDS: Tuple[int, ...] = (3, 4, 5, 6, 7, 8, 9)
CANONICAL_CELLS: List[List[str]] = sorted([dx, dy] for _cid, dx, dy in REGISTERED_CELLS)
BENCH_CELLS: List[List[str]] = [[CELL_OFFSETS[BENCH_CELL_ID][0], CELL_OFFSETS[BENCH_CELL_ID][1]]]
DESIGN_BLOCK_CANONICAL = "canonical"
DESIGN_BLOCK_SEED_TOPUP = "seed_topup"
DESIGN_BLOCK_BENCH_TOPUP = "bench_topup"
DESIGN_BLOCK_WHOLE = "campaign"
# (name, seeds, cells) in carving order: reconstruct_manifests.py removes
# these rectangles from a campaign's rows in this order.
DESIGN_BLOCK_SHAPES: Tuple[Tuple[str, Tuple[int, ...], List[List[str]]], ...] = (
    (DESIGN_BLOCK_CANONICAL, CANONICAL_SEEDS, CANONICAL_CELLS),
    (DESIGN_BLOCK_SEED_TOPUP, SEED_TOPUP_SEEDS, CANONICAL_CELLS),
    (DESIGN_BLOCK_BENCH_TOPUP, BENCH_TOPUP_SEEDS, BENCH_CELLS),
)
KNOWN_DESIGN_BLOCKS = tuple(name for name, _seeds, _cells in DESIGN_BLOCK_SHAPES)


# ---------------------------------------------------------------------------
# Errors and manifest discovery
# ---------------------------------------------------------------------------


class ConformanceError(ValueError):
    """Campaigns disagree on the evaluation protocol or on an undeclared policy field."""

    def __init__(self, message: str, report: Mapping[str, Any]):
        super().__init__(message)
        self.report = dict(report)


def manifest_candidates(results_root: Path, tag: str) -> List[Path]:
    root = Path(results_root)
    return [
        root / ("results_%s" % tag) / "MANIFEST.json",
        root / "manifests" / ("%s.json" % tag),
        root / "results" / "manifests" / ("%s.json" % tag),
        root / ("%s.json" % tag),
    ]


def find_manifest_path(results_root: Path, tag: str) -> Path:
    for candidate in manifest_candidates(results_root, tag):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(manifest_candidates(results_root, tag)[0])


def load_manifest(results_root: Path, tag: str) -> Dict[str, Any]:
    path = find_manifest_path(results_root, tag)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConformanceError(
            "manifest %s is not a JSON object" % path,
            {"schema": REPORT_SCHEMA, "conformant": False, "mismatches": [], "campaigns": [tag]},
        )
    data.setdefault("_manifest_path", str(path))
    data.setdefault("_manifest_sha256", hashlib.sha256(path.read_bytes()).hexdigest())
    if "tag" not in data and "campaign_id" not in data:
        data["tag"] = tag
    return data


def manifest_index(results_root: Path) -> "OrderedDict[str, Path]":
    """Every campaign tag with a manifest under the root, in both layouts."""

    root = Path(results_root)
    found: Dict[str, Path] = {}
    for path in root.glob("results_*/MANIFEST.json"):
        found.setdefault(path.parent.name[len("results_"):], path)
    for directory in (root / "manifests", root / "results" / "manifests"):
        if directory.is_dir():
            for path in directory.glob("*.json"):
                if path.stem.endswith(".original"):
                    continue  # the pre-reconstruction copy kept by reconstruct_manifests.py
                found.setdefault(path.stem, path)
    return OrderedDict(sorted(found.items()))


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def _int_or_none(value: Any, label: str) -> Optional[int]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("%s must be an integer, got bool" % label)
    try:
        return int(str(value).strip())
    except ValueError as error:
        raise ValueError("%s must be an integer, got %r" % (label, value)) from error


def _normalise_cells(cells: Any) -> Optional[List[List[str]]]:
    if cells is None:
        return None
    if not isinstance(cells, (list, tuple)):
        raise ValueError("cells must be a list")
    out = []
    for cell in cells:
        if isinstance(cell, Mapping):
            out.append([format_offset(cell["dx"]), format_offset(cell["dy"])])
        elif isinstance(cell, (list, tuple)) and len(cell) == 2:
            out.append([format_offset(cell[0]), format_offset(cell[1])])
        else:
            raise ValueError("unrecognised cell entry: %r" % (cell,))
    return sorted(out)


def _normalise_seeds(seeds: Any) -> Optional[List[int]]:
    if seeds is None:
        return None
    if not isinstance(seeds, (list, tuple, range)):
        raise ValueError("evaluation seeds must be a list")
    return sorted(int(s) for s in seeds)


def _normalise_states(states: Any) -> Optional[List[str]]:
    if states is None:
        return None
    ids = []
    for state in states:
        if isinstance(state, Mapping):
            ids.append(str(state.get("initial_state_id", state.get("sha256"))))
        else:
            ids.append(str(state))
    return sorted(ids)


def manifest_schema(manifest: Mapping[str, Any]) -> str:
    if manifest.get("schema_version") == MANIFEST_SCHEMA_V2:
        return SCHEMA_V2
    if "tag" in manifest and "rs_idx" in manifest and "cells" in manifest:
        return SCHEMA_LEGACY
    if "tag" in manifest and ("seeds" in manifest or "policies" in manifest):
        return SCHEMA_LEGACY
    return SCHEMA_FOREIGN


def campaign_id_of(manifest: Mapping[str, Any]) -> str:
    for key in ("campaign_id", "tag"):
        value = manifest.get(key)
        if isinstance(value, str) and value:
            return value
    raise ValueError("manifest has neither campaign_id nor tag")


def design_block_name(seeds: Any, cells: Any) -> Optional[str]:
    """The registry name of a (seeds x cells) shape, or None if unrecognised.

    Exact shapes only: canonical = seeds 0-2 x six cells, seed_topup = seeds
    3-5 x six cells, bench_topup = seeds 3-9 x bench.  A partial or extended
    rectangle has no name and `reconstruct_manifests.py` refuses it.
    """

    norm_seeds = _normalise_seeds(seeds) or []
    norm_cells = _normalise_cells(cells) or []
    if not norm_seeds or not norm_cells:
        return None
    for name, shape_seeds, shape_cells in DESIGN_BLOCK_SHAPES:
        if norm_seeds == list(shape_seeds) and norm_cells == shape_cells:
            return name
    return None


def design_block_shape(block_id: str) -> Optional[Tuple[List[int], List[List[str]]]]:
    """(seeds, cells) of a registered block name, or None for an unregistered name."""

    for name, shape_seeds, shape_cells in DESIGN_BLOCK_SHAPES:
        if name == block_id:
            return list(shape_seeds), [list(cell) for cell in shape_cells]
    return None


def _block_pairs(block: Mapping[str, Any]) -> set:
    return {(seed, tuple(cell)) for seed in block["evaluation_seeds"] for cell in block["cells"]}


def design_blocks_of(manifest: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Normalised design blocks of a manifest.

    Explicit ``design_blocks`` (a reconstructed manifest) are validated: ids
    unique, every block a non-empty seeds x cells rectangle, blocks pairwise
    disjoint in (seed, cell), each within the manifest's own seeds/cells, and a
    block that uses a registry name must have that registry shape.  A manifest
    without the field yields ONE implicit block (``explicit = False``) covering
    its whole design, named by shape or ``campaign`` when unrecognised.  A
    manifest attesting no seeds/cells yields an empty list.
    """

    schema = manifest_schema(manifest)
    if schema == SCHEMA_V2:
        source: Mapping[str, Any] = manifest.get("evaluation_protocol") or {}
        seeds = source.get("evaluation_seeds")
    else:
        source = manifest
        seeds = manifest.get("evaluation_seeds", manifest.get("seeds"))
    cells = source.get("cells")
    episodes = source.get("episodes_per_cell")
    raw_blocks = source.get("design_blocks")
    label = "%s:" % campaign_id_of(manifest)
    manifest_seeds = _normalise_seeds(seeds) if seeds is not None else None
    manifest_cells = _normalise_cells(cells) if cells is not None else None
    manifest_episodes = _int_or_none(episodes, label + "episodes_per_cell") if episodes is not None else None

    if raw_blocks is None:
        if not manifest_seeds or not manifest_cells:
            return []
        return [
            {
                "block_id": design_block_name(manifest_seeds, manifest_cells) or DESIGN_BLOCK_WHOLE,
                "evaluation_seeds": manifest_seeds,
                "cells": manifest_cells,
                "episodes_per_cell": manifest_episodes,
                "explicit": False,
            }
        ]

    if not isinstance(raw_blocks, (list, tuple)) or not raw_blocks:
        raise ValueError(label + "design_blocks must be a non-empty list")
    blocks: List[Dict[str, Any]] = []
    for index, raw in enumerate(raw_blocks):
        if not isinstance(raw, Mapping):
            raise ValueError("%sdesign_blocks[%d] must be an object" % (label, index))
        block_id = raw.get("block_id")
        if not isinstance(block_id, str) or not block_id:
            raise ValueError("%sdesign_blocks[%d] lacks block_id" % (label, index))
        block_seeds = _normalise_seeds(raw.get("evaluation_seeds", raw.get("seeds")))
        block_cells = _normalise_cells(raw.get("cells"))
        if not block_seeds or not block_cells:
            raise ValueError("%sdesign block %s must list seeds and cells" % (label, block_id))
        if len(block_seeds) != len(set(block_seeds)):
            raise ValueError("%sdesign block %s repeats a seed" % (label, block_id))
        if manifest_seeds is not None and not set(block_seeds) <= set(manifest_seeds):
            raise ValueError("%sdesign block %s uses seeds outside the manifest's seeds" % (label, block_id))
        if manifest_cells is not None and any(cell not in manifest_cells for cell in block_cells):
            raise ValueError("%sdesign block %s uses cells outside the manifest's cells" % (label, block_id))
        expected = design_block_name(block_seeds, block_cells)
        if block_id in KNOWN_DESIGN_BLOCKS and expected != block_id:
            raise ValueError(
                "%sdesign block %s does not have the %s shape (shape is %s)" % (label, block_id, block_id, expected)
            )
        block_episodes = raw.get("episodes_per_cell", episodes)
        blocks.append(
            {
                "block_id": block_id,
                "evaluation_seeds": block_seeds,
                "cells": block_cells,
                "episodes_per_cell": _int_or_none(block_episodes, label + block_id + ".episodes_per_cell")
                if block_episodes is not None
                else None,
                "explicit": True,
            }
        )
    ids = [block["block_id"] for block in blocks]
    if len(ids) != len(set(ids)):
        raise ValueError(label + "duplicate design block id")
    for i, left in enumerate(blocks):
        for right in blocks[i + 1:]:
            overlap = _block_pairs(left) & _block_pairs(right)
            if overlap:
                raise ValueError(
                    "%sdesign blocks %s and %s overlap on %d (seed, cell) pairs"
                    % (label, left["block_id"], right["block_id"], len(overlap))
                )
    return blocks


def find_design_block(blocks: Sequence[Mapping[str, Any]], block_id: str) -> Optional[Mapping[str, Any]]:
    for block in blocks:
        if block.get("block_id") == block_id:
            return block
    return None


def normalize_manifest(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    """Project any supported manifest onto the comparison view.

    Returns ``{"campaign_id", "schema", "evaluation_protocol", "policy_pipeline",
    "attested_protocol_fields", "design_blocks"}``.  Values are normalised so
    that a legacy ``"5"`` and a v2 ``5`` compare equal and cells are order-free.
    """

    schema = manifest_schema(manifest)
    campaign_id = campaign_id_of(manifest)
    protocol: Dict[str, Any] = {}
    pipeline: Dict[str, Any] = {}

    if schema == SCHEMA_V2:
        raw_protocol = manifest.get("evaluation_protocol") or {}
        raw_pipeline = manifest.get("policy_pipeline") or {}
        for field in EVALUATION_PROTOCOL_FIELDS:
            if field in raw_protocol:
                protocol[field] = raw_protocol[field]
        for field in POLICY_PIPELINE_FIELDS:
            if field in raw_pipeline:
                pipeline[field] = raw_pipeline[field]
    else:
        for field, target in LEGACY_FIELD_ALIASES.items():
            if field in manifest:
                protocol[target] = manifest[field]
        for field in EVALUATION_PROTOCOL_FIELDS:
            if field in manifest:
                protocol[field] = manifest[field]
        for field in POLICY_PIPELINE_FIELDS:
            if field in manifest:
                pipeline[field] = manifest[field]

    label = "%s:" % campaign_id
    if "task_id" in protocol:
        protocol["task_id"] = _int_or_none(protocol["task_id"], label + "task_id")
    if "rs_idx" in protocol:
        protocol["rs_idx"] = _int_or_none(protocol["rs_idx"], label + "rs_idx")
    if "episodes_per_cell" in protocol:
        protocol["episodes_per_cell"] = _int_or_none(
            protocol["episodes_per_cell"], label + "episodes_per_cell"
        )
    if "n_action_steps" in protocol:
        # Legacy manifests wrote the shipped horizon as "checkpoint_default"
        # when the checkpoint's own n_action_steps was used; keep that text as
        # a comparable sentinel instead of guessing a number for it.
        value = protocol["n_action_steps"]
        try:
            protocol["n_action_steps"] = _int_or_none(value, label + "n_action_steps")
        except ValueError:
            protocol["n_action_steps"] = str(value).strip()
    if "episode_horizon" in protocol:
        protocol["episode_horizon"] = _int_or_none(
            protocol["episode_horizon"], label + "episode_horizon"
        )
    if "cells" in protocol:
        protocol["cells"] = _normalise_cells(protocol["cells"])
    if "evaluation_seeds" in protocol:
        protocol["evaluation_seeds"] = _normalise_seeds(protocol["evaluation_seeds"])
    if "initial_states" in protocol:
        protocol["initial_states"] = _normalise_states(protocol["initial_states"])
    if "policies" in pipeline and isinstance(pipeline["policies"], (list, tuple)):
        pipeline["policies"] = sorted(str(p) for p in pipeline["policies"])

    return {
        "campaign_id": campaign_id,
        "schema": schema,
        "evaluation_protocol": protocol,
        "policy_pipeline": pipeline,
        "attested_protocol_fields": sorted(protocol),
        "design_blocks": design_blocks_of(manifest),
    }


def _project_protocol(view: Mapping[str, Any], block: Mapping[str, Any]) -> Dict[str, Any]:
    """The comparison view's evaluation protocol restricted to one design block."""

    protocol = dict(view["evaluation_protocol"])
    protocol["cells"] = list(block["cells"])
    protocol["evaluation_seeds"] = list(block["evaluation_seeds"])
    if block.get("episodes_per_cell") is not None:
        protocol["episodes_per_cell"] = block["episodes_per_cell"]
    return protocol


def campaign_protocol_hash(
    manifest: Mapping[str, Any], design_block: Optional[str] = None
) -> Tuple[str, str]:
    """(sha256, scope) of the evaluation protocol a manifest can attest.

    For a v2 manifest this is the sealed `evaluation_protocol_sha256`
    (recomputed, so a tampered `hashes` block cannot be echoed).  For a legacy
    manifest it is the hash of the seven attestable fields, namespaced so it
    can never collide with a v2 protocol hash.

    With ``design_block`` the legacy hash covers that block's cells, seeds and
    episodes instead of the campaign's union, under the SAME scope label, so a
    canonical row of a reconstructed two-block campaign hashes identically to a
    row of a campaign that only ever ran the canonical design.  A manifest
    that lacks the block raises ``ValueError``.
    """

    view = normalize_manifest(manifest)
    if view["schema"] == SCHEMA_V2:
        return evaluation_protocol_hash(manifest["evaluation_protocol"]), "v2_evaluation_protocol"
    protocol = view["evaluation_protocol"]
    if design_block is not None:
        block = find_design_block(view["design_blocks"], design_block)
        if block is None:
            raise ValueError(
                "campaign %s has no design block %r (blocks: %s)"
                % (view["campaign_id"], design_block, [b["block_id"] for b in view["design_blocks"]])
            )
        protocol = _project_protocol(view, block)
    payload = {
        "scope": "legacy_campaign_fields",
        "fields": {f: protocol.get(f) for f in LEGACY_PROTOCOL_FIELDS},
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest(), "legacy_campaign_fields"


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _as_manifest_map(manifests: Any) -> "OrderedDict[str, Mapping[str, Any]]":
    if isinstance(manifests, Mapping) and not (
        "schema_version" in manifests or "tag" in manifests
    ):
        items = list(manifests.items())
    elif isinstance(manifests, Mapping):
        items = [(campaign_id_of(manifests), manifests)]
    else:
        items = []
        for entry in manifests:
            data = getattr(entry, "data", entry)
            if not isinstance(data, Mapping):
                raise TypeError("manifest entries must be mappings, got %r" % type(entry))
            items.append((campaign_id_of(data), data))
    seen = OrderedDict()
    for tag, data in items:
        if tag in seen:
            raise ValueError("duplicate campaign id in conformance group: %s" % tag)
        seen[tag] = getattr(data, "data", data)
    if len(seen) == 0:
        raise ValueError("conformance group is empty")
    return seen


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _resolve_fields(fields: Optional[Iterable[str]]) -> Tuple[str, ...]:
    if fields is None:
        return EVALUATION_PROTOCOL_FIELDS
    resolved = []
    for field in fields:
        field = LEGACY_FIELD_ALIASES.get(field, field)
        if field not in EVALUATION_PROTOCOL_FIELDS:
            raise ValueError("unknown evaluation-protocol field: %s" % field)
        resolved.append(field)
    return tuple(resolved)


def compare(
    manifests: Any,
    fields: Optional[Iterable[str]] = None,
    *,
    allowed_policy_differences: Optional[Iterable[str]] = None,
    design_block: Optional[str] = None,
) -> Dict[str, Any]:
    """Structured comparison of a group of manifests (never raises on mismatch).

    ``design_block`` names the block a contrast actually draws its rows from
    (`canonical`, `bench_topup`, ...).  Every campaign is then compared on
    that block's cells/seeds/episodes; a campaign without the block is a
    mismatch of kind ``design_block_missing``.  With or without it, the report
    carries ``design_blocks`` (inventory per campaign) and
    ``design_block_differences`` (blocks not shared by every campaign).
    """

    group = _as_manifest_map(manifests)
    views = OrderedDict((tag, normalize_manifest(m)) for tag, m in group.items())
    protocol_fields = _resolve_fields(fields)
    schemas = {tag: view["schema"] for tag, view in views.items()}
    all_legacy = all(s != SCHEMA_V2 for s in schemas.values())

    block_inventory = OrderedDict(
        (tag, [block["block_id"] for block in view["design_blocks"]]) for tag, view in views.items()
    )
    block_ids: List[str] = []
    for ids in block_inventory.values():
        for block_id in ids:
            if block_id not in block_ids:
                block_ids.append(block_id)
    design_block_differences = []
    for block_id in block_ids:
        present = [tag for tag, ids in block_inventory.items() if block_id in ids]
        absent = [tag for tag, ids in block_inventory.items() if block_id not in ids]
        if absent:
            design_block_differences.append(
                {"block_id": block_id, "present_in": present, "absent_in": absent}
            )

    block_mismatch: Optional[Dict[str, Any]] = None
    if design_block is not None:
        missing = [tag for tag, view in views.items() if find_design_block(view["design_blocks"], design_block) is None]
        if missing:
            block_mismatch = {
                "path": "design_blocks.%s" % design_block,
                "kind": "design_block_missing",
                "values": dict(block_inventory),
                "missing_in": missing,
            }
        projected = OrderedDict()
        for tag, view in views.items():
            block = find_design_block(view["design_blocks"], design_block)
            if block is None:
                projected[tag] = view
            else:
                projected[tag] = dict(view, evaluation_protocol=_project_protocol(view, block))
        views = projected

    if allowed_policy_differences is None:
        allowed = set(LEGACY_POLICY_FIELDS) if all_legacy else set()
        allowed_source = "legacy_default" if all_legacy else "none_declared"
    else:
        allowed = {str(f) for f in allowed_policy_differences}
        allowed_source = "caller"
    unknown = sorted(allowed - set(POLICY_PIPELINE_FIELDS))
    if unknown:
        raise ValueError("allowed_policy_differences names non-policy fields: %s" % ", ".join(unknown))

    mismatches: List[Dict[str, Any]] = []
    if block_mismatch is not None:
        mismatches.append(block_mismatch)
    agreed: Dict[str, Any] = {}
    unverified: List[str] = []
    for field in protocol_fields:
        present = {tag: field in view["evaluation_protocol"] for tag, view in views.items()}
        values = {
            tag: view["evaluation_protocol"].get(field) for tag, view in views.items()
        }
        if not any(present.values()):
            unverified.append(field)
            continue
        if not all(present.values()):
            mismatches.append(
                {
                    "path": "evaluation_protocol.%s" % field,
                    "kind": "unattested",
                    "values": values,
                    "missing_in": sorted(tag for tag, ok in present.items() if not ok),
                }
            )
            continue
        if len({_json_key(v) for v in values.values()}) > 1:
            mismatches.append(
                {"path": "evaluation_protocol.%s" % field, "kind": "value", "values": values}
            )
        else:
            agreed[field] = next(iter(values.values()))

    policy_differences: List[Dict[str, Any]] = []
    for field in POLICY_PIPELINE_FIELDS:
        values = {
            tag: view["policy_pipeline"].get(field)
            for tag, view in views.items()
            if field in view["policy_pipeline"]
        }
        if not values:
            continue
        if len(values) == len(views) and len({_json_key(v) for v in values.values()}) <= 1:
            continue
        full = {tag: view["policy_pipeline"].get(field) for tag, view in views.items()}
        entry = {
            "path": "policy_pipeline.%s" % field,
            "values": full,
            "allowed": field in allowed,
        }
        policy_differences.append(entry)
        if field not in allowed:
            mismatches.append(
                {
                    "path": "policy_pipeline.%s" % field,
                    "kind": "undeclared_policy_difference",
                    "values": full,
                }
            )

    return {
        "schema": REPORT_SCHEMA,
        "canonicality": CANONICAL,
        "conformant": not mismatches,
        "campaigns": list(views),
        "manifest_schemas": schemas,
        "conformance_level": "CAMPAIGN_LEVEL_LEGACY" if not all(
            s == SCHEMA_V2 for s in schemas.values()
        ) else "ROW_STATE_HASHED",
        "compared_fields": list(protocol_fields),
        "evaluation_protocol": agreed,
        "mismatches": mismatches,
        "policy_differences": policy_differences,
        "allowed_policy_differences": sorted(allowed),
        "allowed_policy_differences_source": allowed_source,
        "unverified_fields": unverified,
        "design_block": design_block,
        "design_blocks": dict(block_inventory),
        "design_block_differences": design_block_differences,
        "protocol_hashes": {
            tag: (
                dict(zip(("sha256", "scope"), campaign_protocol_hash(m, design_block)))
                if design_block is None or find_design_block(views[tag]["design_blocks"], design_block) is not None
                else {"sha256": None, "scope": "design_block_missing"}
            )
            for tag, m in group.items()
        },
    }


def _resolve_group(manifests_or_root: Any, tags: Optional[Sequence[str]]) -> Any:
    if isinstance(manifests_or_root, (str, Path)):
        if not tags:
            raise ValueError("require_conformance(results_root, tags): tags are required")
        root = Path(manifests_or_root)
        return OrderedDict((tag, load_manifest(root, tag)) for tag in tags)
    if tags:
        raise ValueError("tags are only used together with a results root")
    return manifests_or_root


def _format_failure(report: Mapping[str, Any]) -> str:
    lines = ["campaigns %s were not measured alike:" % sorted(report["campaigns"])]
    for item in report["mismatches"]:
        lines.append(
            "  %s [%s]: %s"
            % (
                item["path"],
                item["kind"],
                ", ".join("%s=%s" % (tag, json.dumps(v, default=str)) for tag, v in item["values"].items()),
            )
        )
    if report["unverified_fields"]:
        lines.append("  (unverified by every manifest: %s)" % ", ".join(report["unverified_fields"]))
    if report.get("design_block_differences"):
        for item in report["design_block_differences"]:
            lines.append(
                "  design block %s: present in %s, absent in %s"
                % (item["block_id"], ", ".join(item["present_in"]), ", ".join(item["absent_in"]))
            )
    return "\n".join(lines)


def conformance_report(
    manifests_or_root: Any,
    tags: Optional[Sequence[str]] = None,
    *,
    allowed_policy_differences: Optional[Iterable[str]] = None,
    fields: Optional[Iterable[str]] = None,
    design_block: Optional[str] = None,
) -> Dict[str, Any]:
    """The structured report, whether or not the group conforms (audit use)."""

    return compare(
        _resolve_group(manifests_or_root, tags),
        fields,
        allowed_policy_differences=allowed_policy_differences,
        design_block=design_block,
    )


def require_conformance(
    manifests_or_root: Any,
    tags: Optional[Sequence[str]] = None,
    fields: Optional[Iterable[str]] = None,
    *,
    allowed_policy_differences: Optional[Iterable[str]] = None,
    design_block: Optional[str] = None,
) -> Dict[str, Any]:
    """Raise `ConformanceError` unless every campaign was measured the same way.

    Accepts either ``(results_root, [tag, ...])`` or a list/dict of manifest
    objects.  Returns the structured report on success so an aggregator can
    embed it in its output.  Call it before computing a contrast: a mismatched
    contrast is not a weaker result, it is a different quantity.  Name the
    ``design_block`` the contrast draws from when a campaign in the group
    carries more than one block; the report then states which campaigns carry
    which blocks instead of the caller narrowing ``fields``.
    """

    report = conformance_report(
        manifests_or_root,
        tags,
        allowed_policy_differences=allowed_policy_differences,
        fields=fields,
        design_block=design_block,
    )
    if not report["conformant"]:
        raise ConformanceError(_format_failure(report), report)
    return report


def noncanonical_report(
    manifests_or_root: Any,
    tags: Optional[Sequence[str]] = None,
    *,
    reason: str,
    allowed_policy_differences: Optional[Iterable[str]] = None,
    design_block: Optional[str] = None,
) -> Dict[str, Any]:
    """Debug-only entry point.  Never raises; the result is unpublishable.

    Every value that flows through here is stamped NONCANONICAL so that the
    only thing an aggregator can write from it is a NONCANONICAL artifact,
    which `make_review_bundle.py` rejects.
    """

    if not reason or not reason.strip():
        raise ValueError("noncanonical_report requires a written reason")
    report = conformance_report(
        manifests_or_root,
        tags,
        allowed_policy_differences=allowed_policy_differences,
        design_block=design_block,
    )
    report["canonicality"] = NONCANONICAL
    report["provenance_status"] = NONCANONICAL
    report["bypass_reason"] = reason.strip()
    report["conformant_before_bypass"] = report["conformant"]
    report["conformant"] = False
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _audit(results_root: Path) -> int:
    index = manifest_index(results_root)
    by_family: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for tag, path in index.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        if manifest_schema(data) == SCHEMA_FOREIGN:
            continue
        data.setdefault("tag", tag)
        family = tag.split("_t")[0]
        by_family.setdefault(family, {})[tag] = data
    print("%d campaigns in %d families" % (sum(len(v) for v in by_family.values()), len(by_family)))
    worst = 0
    for family, manifests in sorted(by_family.items()):
        values = {tag: normalize_manifest(m)["evaluation_protocol"].get("rs_idx") for tag, m in manifests.items()}
        distinct = sorted(set(values.values()), key=str)
        flag = "  <-- MIXED" if len(distinct) > 1 else ""
        print("  %-14s rs_idx %s%s" % (family, distinct, flag))
        worst = max(worst, int(len(distinct) > 1))
    for group in (("r3rep", "r3frz", "r3dose"), ("r3rep", "o1"), ("r3rep", "o1cov")):
        seen = {
            f: sorted(
                {normalize_manifest(m)["evaluation_protocol"].get("rs_idx") for m in by_family.get(f, {}).values()},
                key=str,
            )
            for f in group
            if f in by_family
        }
        if len({_json_key(v) for v in seen.values()}) > 1:
            print("  CONTRAST BROKEN across %s: %s" % (group, seen))
            worst = 1
    return worst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=Path("."))
    parser.add_argument("--group", nargs="*", default=None, help="campaign tags that a contrast will combine")
    parser.add_argument(
        "--allow-policy-difference",
        nargs="*",
        default=None,
        metavar="FIELD",
        help="policy-pipeline fields declared to differ (default: legacy 'policies' only)",
    )
    parser.add_argument(
        "--design-block",
        default=None,
        metavar="BLOCK",
        help="compare the campaigns on this design block (canonical, bench_topup, ...) instead of their whole design",
    )
    parser.add_argument("--audit", action="store_true", help="report rs_idx (and friends) across every campaign found")
    parser.add_argument("--json", action="store_true", help="print the structured report")
    args = parser.parse_args()

    if args.audit:
        return _audit(args.results_root)
    if not args.group:
        parser.error("give --group TAG [TAG ...] or --audit")
    try:
        report = require_conformance(
            args.results_root,
            args.group,
            allowed_policy_differences=args.allow_policy_difference,
            design_block=args.design_block,
        )
    except FileNotFoundError as missing:
        print("missing manifest: %s" % missing, file=sys.stderr)
        return 2
    except ConformanceError as error:
        if args.json:
            print(json.dumps(error.report, indent=1, sort_keys=True, default=str))
        print(str(error), file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=1, sort_keys=True, default=str))
    else:
        print(
            "conformant: %s agree on %s (%s%s)"
            % (
                " ".join(args.group),
                ", ".join(report["compared_fields"]),
                report["conformance_level"],
                "; design block %s" % report["design_block"] if report["design_block"] else "",
            )
        )
        for item in report["design_block_differences"]:
            print(
                "  design block %s: present in %s, absent in %s"
                % (item["block_id"], ", ".join(item["present_in"]), ", ".join(item["absent_in"]))
            )
    return 0


__all__ = [
    "BENCH_CELLS",
    "BENCH_CELL_ID",
    "BENCH_TOPUP_SEEDS",
    "CANONICAL",
    "CANONICAL_CELLS",
    "CANONICAL_SEEDS",
    "CELL_OFFSETS",
    "ConformanceError",
    "DESIGN_BLOCK_BENCH_TOPUP",
    "DESIGN_BLOCK_CANONICAL",
    "DESIGN_BLOCK_SEED_TOPUP",
    "DESIGN_BLOCK_SHAPES",
    "DESIGN_BLOCK_WHOLE",
    "EVALUATION_PROTOCOL_FIELDS",
    "KNOWN_DESIGN_BLOCKS",
    "LEGACY_POLICY_FIELDS",
    "LEGACY_PROTOCOL_FIELDS",
    "NONCANONICAL",
    "POLICY_PIPELINE_FIELDS",
    "PROTOCOL_FIELDS",
    "REGISTERED_CELLS",
    "REPORT_SCHEMA",
    "SEED_TOPUP_SEEDS",
    "campaign_id_of",
    "campaign_protocol_hash",
    "cell_id_for",
    "compare",
    "conformance_report",
    "design_block_name",
    "design_block_shape",
    "design_blocks_of",
    "find_design_block",
    "find_manifest_path",
    "format_offset",
    "load_manifest",
    "manifest_index",
    "manifest_schema",
    "noncanonical_report",
    "normalize_manifest",
    "require_conformance",
]


if __name__ == "__main__":
    sys.exit(main())
