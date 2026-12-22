#!/usr/bin/env python3
"""O1: separate unique-demo COUNT from EXPOSURE from UPDATE SCOPE.

The n=50 arm in Phase 2c changed four things at once: unique demonstrations,
their diversity, per-example repetition, and effective epochs, because the
update budget was held at 12000 either way. B-prime survives as stated under any
of them, but a claim about *which* factor carries the harm needs them separated.

The factorial, per task, at the primary horizon h=5:

    unique count   50 (three independent random subsets, seeds 11/12/13)
                   vs 200 (the Phase-2 curated arm)
    exposure       fixed total updates (12000) vs fixed per-example exposure
                   (3000 at n=50, which matches 12000 at n=200 in passes/demo)
    update scope   full model vs frozen backbone

Readings that the contrasts distinguish:

  - harm tracks COUNT if n=200 collapses under BOTH exposure schedules while
    all n=50 variants do not;
  - harm tracks EXPOSURE if fixed-per-example n=50 collapses the way n=200 does;
  - the frozen scope was predicted protective in every cell;
  - if the random 50-subsets disagree with the original first-50 arm beyond CI
    overlap, the first-50 result was subset-idiosyncratic and the random subsets
    are canonical.

This script reports the arms and the contrasts; it does not choose between the
readings, because which one holds is what the numbers are for.

Design of the analysis:

  * The reference masks are LOADED from the hashed artifact
    `results/REFERENCE_MASKS.v1.json` (+ `.sha256`) through
    `build_reference_masks.load_reference_masks`; no literal mask lives here.
  * The bootstrap is JOINT per task: every replicate draws one training-seed
    resample shared by every arm and base, one subset resample shared by the
    random-50 arms, and one evaluation plan per campaign scope (see
    `evaluation_plan_scope`), then computes ALL contrasts of that task from the
    same draw.  The 21 reference-field contrasts (7 arms x 3 tasks; base is
    not a member) go through `bootstrap_o1_family`: studentized max-|T|,
    simultaneous two-sided intervals, simultaneous one-sided upper bounds, and
    the familywise verdict max_j U_j < 0.
  * The TOST blindness count (contrasts whose standard score stays within +-eps of
    the base) is reported as a descriptive statistic.

Reads the episode-level CSV so the intervals are the same hierarchical bootstrap
as `phase1_stats.py` and `control_cis.py`: data-subset draw and training seed
are top-level clusters, then one evaluation plan per replicate over eval-seed
slots and INITIAL STATES.

The sampling unit is the initial state. An earlier version of the plan drew a
separate episode index vector per (cell, evaluation-seed slot); the campaign
measures the same 20 official states in
every cell and at every seed, so that counted repeated measurements of one
state as fresh states and every interval here was too narrow. Point estimates
never read the plan and are unchanged; see `bootstrap_utils` for the algebra.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bootstrap_utils import (  # noqa: E402
    BootstrapDesignError,
    SharedOutcomeResamplingPlan,
    draw_evaluation_plan,
    percentile_interval,
    studentized_max_t,
)
from phase1_stats import BENCH, OFF, load, stat_mean  # noqa: E402

TASKS = (0, 5, 8)
HORIZON = 5
SUBSETS = ("11", "12", "13")
TRAINING_SEEDS = (1, 2, 3)
BASE_POLICY = "pi05_libero_ckpt"
TAIL = "_checkpoints_last_pretrained_model"

# Formal blindness: an arm shows a BLIND REGRESSION on a task
# when the reference field is significantly damaged while the benchmark point is
# practically equivalent to base. "Significantly damaged" = the 95% bootstrap CI
# of delta-reference-field lies entirely below zero. "Practically equivalent" =
# TOST-style: the 90% bootstrap CI of delta-bench lies inside (-eps, +eps).
# eps = 0.05 is one episode in the 20-episode benchmark block; 0.10 is reported
# as sensitivity. This count is descriptive.
BLIND_EPS_PRIMARY = 0.05
BLIND_EPS_SENSITIVITY = 0.10
BLINDNESS_STATUS = "descriptive"

EXPECTED_EVAL_SEEDS = (0, 1, 2)
EXPECTED_EPISODES = 20
BENCH_TOPUP_SEEDS = (3, 4, 5, 6, 7, 8, 9)

FAMILY_SEED = 20260902
FAMILY_REPLICATES = 20000
FAMILY_SIZE = 21
# A canonical O1 table needs at least 19,999 VALID joint
# replicates per task, as an ABSOLUTE count (not relative to `--replicates`).
# A run with fewer (a fixture, a smoke run, a truncated run) is written under a
# `*_NONCANONICAL` prefix and stamped NONCANONICAL in its header and JSON, the
# way `aggregate_controls.py --skip-conformance` does, so `make_review_bundle`
# refuses it. `--replicates` stays available for tests and fixtures.
CANONICAL_MIN_VALID_REPLICATES = FAMILY_REPLICATES - 1
CANONICAL = "CANONICAL"
NONCANONICAL = "NONCANONICAL"

REFERENCE_MASK_ARTIFACT = Path("results/REFERENCE_MASKS.v1.json")
REFERENCE_MASK_SCHEMA = "libero_object_support.reference_masks.v1"
MANIFEST_ROOT = Path("results/manifests")

# The bench top-up campaigns (o1bench, and the merge/lora tags whose manifests
# record the top-up design) add evaluation seeds 3-9 and hold the bench cell
# only, BY DESIGN; a pooled-bench conformance group therefore compares the
# fields that must still agree and declares cells/seeds as designed differences.
CONFORMANCE_POOL_FIELDS = ("suite", "task_id", "rs_idx", "episodes_per_cell", "n_action_steps")


# --------------------------------------------------------------------------- #
# Mandatory protocol conformance
# --------------------------------------------------------------------------- #


def conformance_summary(report: dict) -> dict:
    """The part of a conformance report an aggregator embeds in its output."""
    keys = ("campaigns", "conformant", "canonicality", "conformance_level", "compared_fields",
            "unverified_fields", "design_block", "design_blocks", "design_block_differences",
            "protocol_hashes")
    return {key: report.get(key) for key in keys}


def _block_differences_text(group: dict) -> str:
    """'bench_topup: absent in r3rep_t0_h5, r3frz10_t0_h5' for every block that
    not every campaign of the group carries (the declared design difference)."""
    items = group.get("design_block_differences") or []
    if not items:
        return "none (every campaign carries the same blocks)"
    return "; ".join(f"{d.get('block_id')}: absent in {', '.join(d.get('absent_in') or [])}" for d in items)


def conformance_lines(conformance: dict) -> list:
    """Markdown lines naming, per conformance group, WHICH fields were compared
    (a pooled-bench group is narrowed by design), which design block the group
    was projected onto and which blocks differ across its campaigns, and which
    fields no manifest could attest, so every narrowing or declared difference
    is visible in the table and not only in the JSON."""
    lines = ["", "## Protocol conformance (mandatory, no skip flag)", "",
             f"Root `{conformance.get('root')}`; designed differences: {conformance.get('designed_differences')}.",
             "", "| group | campaigns | level | design block | compared fields | unverified by every manifest | block differences (declared) |",
             "|---|---|---|---|---|---|---|"]
    for name, group in conformance.get("groups", {}).items():
        campaigns = ", ".join(group.get("campaigns") or [])
        compared = ", ".join(group.get("compared_fields") or [])
        unverified = ", ".join(group.get("unverified_fields") or []) or "--"
        block = group.get("design_block") or "-- (whole manifest)"
        lines.append(f"| {name} | {campaigns} | {group.get('conformance_level')} | {block} | {compared} | "
                     f"{unverified} | {_block_differences_text(group)} |")
    return lines


def canonicality_of(valid_counts: dict, minimum: int = CANONICAL_MIN_VALID_REPLICATES) -> tuple:
    """(CANONICAL | NONCANONICAL, reason). Canonical iff EVERY task reached the
    absolute floor of valid joint replicates; a missing task counts as zero."""
    short = {str(t): int(valid_counts.get(t) or 0) for t in TASKS if int(valid_counts.get(t) or 0) < int(minimum)}
    if short:
        detail = ", ".join(f"task {t}: {n}" for t, n in short.items())
        return NONCANONICAL, (f"valid joint replicates below the absolute canonical floor of {minimum} "
                              f"per task ({detail}); inspection only, not publishable")
    return CANONICAL, f"every task holds >= {minimum} valid joint replicates"


def noncanonical_prefix(out_prefix: Path) -> Path:
    """`results/o1_x` -> `results/o1_x_NONCANONICAL` (idempotent)."""
    out_prefix = Path(out_prefix)
    if out_prefix.name.endswith("_" + NONCANONICAL):
        return out_prefix
    return out_prefix.with_name(out_prefix.name + "_" + NONCANONICAL)


def check_conformance(results_root: Path) -> dict:
    """MANDATORY: raise `ConformanceError` unless every campaign
    entering an O1 contrast was measured alike. Two groups per task: the
    canonical campaigns (every field a legacy manifest attests) and the
    pooled-bench group including the top-up campaign (`CONFORMANCE_POOL_FIELDS`;
    the top-up's extra seeds and bench-only cell list are designed). There is
    no skip flag; a mismatch stops the generator before any output is written."""
    from protocol_conformance import require_conformance  # noqa: WPS433
    groups = {}
    for task in TASKS:
        canonical = sorted({canonical_campaign(task, arm) for arm in ARMS})
        pool = sorted(set(canonical) | {topup_campaign(task)})
        groups[f"t{task}/canonical"] = conformance_summary(require_conformance(results_root, canonical))
        groups[f"t{task}/bench_pool"] = conformance_summary(
            require_conformance(results_root, pool, fields=CONFORMANCE_POOL_FIELDS))
    return {
        "root": str(results_root), "mandatory": True, "skip_flag": None,
        "designed_differences": "bench top-up campaigns add evaluation seeds 3-9 and hold the bench cell only",
        "groups": groups,
        "summary": f"{len(groups)} groups conformant ({groups[next(iter(groups))]['conformance_level']})",
    }


# --------------------------------------------------------------------------- #
# Reference masks: artifact only
# --------------------------------------------------------------------------- #


class ReferenceMaskUnavailableError(RuntimeError):
    """The hashed reference-mask artifact (or its loader) is not available."""


_CELL_ID_RE = re.compile(r"^([pm])(\d+)([xy])$")


def _fmt_offset(value) -> str:
    """Canonical CSV spelling of a cell offset: 0.04 -> '0.04', -0.08 -> '-0.08', 0 -> '0'."""
    return f"{float(value):g}"


def cell_from_entry(cell_id: str, entry) -> tuple:
    """(dx, dy) strings for one artifact cell, from explicit dx/dy fields when
    present, else from the cell id ('p004x' = +0.04 on x, 'm008y' = -0.08 on y,
    'bench' = the benchmark point)."""
    if isinstance(entry, dict) and "dx" in entry and "dy" in entry:
        return (_fmt_offset(entry["dx"]), _fmt_offset(entry["dy"]))
    if cell_id == "bench":
        return ("0", "0")
    match = _CELL_ID_RE.match(cell_id)
    if match is None:
        raise ReferenceMaskUnavailableError(
            f"reference-mask cell {cell_id!r} carries no dx/dy and is not a parsable cell id")
    sign = -1.0 if match.group(1) == "m" else 1.0
    value = sign * int(match.group(2)) / 100.0
    return (_fmt_offset(value), "0") if match.group(3) == "x" else ("0", _fmt_offset(value))


def _detached_sha(sha_path: Path) -> str:
    text = sha_path.read_text().strip()
    return text.split()[0] if text else ""


def load_reference_masks(artifact: Path = REFERENCE_MASK_ARTIFACT, sha_path: Path = None) -> dict:
    """Load the hashed reference-mask artifact and return

        {"masks": {task: ((dx, dy), ...)}, "sha256": ..., "threshold": ...,
         "artifact": ..., "schema": ...}

    The masks are the PASSING off-support cells per task, ordered by the
    six-cell registry (`phase1_stats.OFF`); the bench cell is never part of a
    field. The loader is `build_reference_masks.load_reference_masks`;
    it verifies the detached SHA-256. If the module or
    the artifact is absent this raises `ReferenceMaskUnavailableError`, and the
    generators stop: there is no literal fallback by design.
    """
    artifact = Path(artifact)
    sha_path = Path(sha_path) if sha_path is not None else artifact.with_suffix(".sha256")
    try:
        import build_reference_masks  # noqa: WPS433  (lazy: the module is another agent's)
    except ImportError as missing:
        raise ReferenceMaskUnavailableError(
            "REFERENCE MASKS UNAVAILABLE: scripts/build_reference_masks.py is not present "
            "(owned by the protocol/data agent); the O1/baselines/trajectory generators "
            "cannot run without the hashed artifact") from missing
    if not artifact.is_file() or not sha_path.is_file():
        raise ReferenceMaskUnavailableError(
            f"REFERENCE MASKS UNAVAILABLE: {artifact} and {sha_path} must both exist "
            "(build them with scripts/build_reference_masks.py)")
    payload = build_reference_masks.load_reference_masks(artifact, sha_path)
    schema = payload.get("schema")
    if schema != REFERENCE_MASK_SCHEMA:
        raise ReferenceMaskUnavailableError(
            f"reference-mask artifact schema {schema!r} != {REFERENCE_MASK_SCHEMA!r}")
    tasks = payload.get("tasks") or {}
    masks = {}
    for task in TASKS:
        entry = tasks.get(str(task))
        if entry is None:
            raise ReferenceMaskUnavailableError(f"reference-mask artifact has no task {task}")
        cells = entry.get("cells") or {}
        passing = set()
        for cell_id, cell in cells.items():
            if not (isinstance(cell, dict) and bool(cell.get("pass"))):
                continue
            dxdy = cell_from_entry(cell_id, cell)
            if dxdy == BENCH:
                continue  # the benchmark point is never part of a field
            if dxdy not in OFF:
                raise ReferenceMaskUnavailableError(
                    f"task {task}: passing cell {cell_id!r} -> {dxdy} is not in the six-cell registry")
            passing.add(dxdy)
        if not passing:
            raise ReferenceMaskUnavailableError(f"task {task}: no passing reference cell")
        masks[task] = tuple(c for c in OFF if c in passing)
    return {
        "masks": masks,
        "sha256": _detached_sha(sha_path),
        "threshold": payload.get("threshold"),
        "artifact": str(artifact),
        "schema": schema,
    }


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #


def block_complete(block) -> bool:
    """Every (eval seed, cell) slot present with EXACTLY the protocol's 20
    episodes. `stat_mean` alone tolerates short blocks (its episode resample
    indexes modulo the length), so a truncated evaluation could silently enter
    the bootstrap; this is a hard gate instead."""
    for seed in EXPECTED_EVAL_SEEDS:
        cells = block.get(seed)
        if cells is None:
            return False
        for cell in OFF + (BENCH,):
            eps = cells.get(cell)
            if eps is None or len(eps) != EXPECTED_EPISODES:
                return False
    return True


def o1_policy(task: int, tseed: int, subset: str, exposure: str, scope: str) -> str:
    suffix = "_ep" if exposure == "epoch" else ""
    if scope == "frozen":
        suffix += "_frz"
    return f"outputs_train_pi05_vla_curated_n200_task{task}_ts{tseed}_n50s{subset}{suffix}{TAIL}"


def n200_policy(task: int, tseed: int, scope: str) -> str:
    suffix = "_frz" if scope == "frozen" else ""
    return f"outputs_train_pi05_vla_curated_n200_task{task}_ts{tseed}{suffix}{TAIL}"


def first50_policy(task: int, tseed: int) -> str:
    return f"outputs_train_pi05_vla_curated_n200_task{task}_ts{tseed}_n50{TAIL}"


def canonical_campaign(task: int, arm) -> str:
    """The campaign tag holding an arm's canonical (3 seeds x 6 cells) blocks."""
    if arm["kind"] == "o1":
        return f"o1_t{task}_h{HORIZON}"
    if arm["kind"] == "n200":
        # r3frz10, not r3frz: the original frozen campaign ran at RS_IDX=0
        # while everything else here is RS_IDX=10 (2026-08-30).
        return f"r3frz10_t{task}_h{HORIZON}" if arm["scope"] == "frozen" else f"r3rep_t{task}_h{HORIZON}"
    if arm["kind"] == "first50":
        return f"r3dose10_t{task}_h{HORIZON}"  # same defect, same correction
    return f"r3rep_t{task}_h{HORIZON}"


def topup_campaign(task: int) -> str:
    return f"o1bench_t{task}_h{HORIZON}"


def arm_key(task: int, arm, tseed, subset):
    if arm["kind"] == "o1":
        policy = o1_policy(task, tseed, subset, arm["exposure"], arm["scope"])
    elif arm["kind"] == "n200":
        policy = n200_policy(task, tseed, arm["scope"])
    elif arm["kind"] == "first50":
        policy = first50_policy(task, tseed)
    else:
        policy = BASE_POLICY
    return (canonical_campaign(task, arm), policy)


def merged_bench_block(data, task, key):
    """The bench cell now carries TEN eval seeds: 0-2 from the original
    campaign and 3-9 from the o1bench top-up (same policies, bench cell only,
    fresh policy-RNG seeds; run 2026-08-31 because three seeds could not
    certify +-0.05 TOST equivalence regardless of how many episodes each held).
    Same-states fact (2026-09-02): per the verified identity rule
    (results/state_maps/*), reset i consumes official initial state i
    independent of the seed, so the pooled 10-seed benchmark is 10 policy-RNG
    replicates x the same 20 official initial states = 200 episodes on 20
    states, not 200 states. Returns a seed->cells dict restricted to the bench
    cell, or None if any of the ten seed blocks is missing or short."""
    campaign, policy = key
    original = data.get(key)
    topup = data.get((topup_campaign(task), policy))
    if original is None or topup is None:
        return None
    merged = {}
    for seed in EXPECTED_EVAL_SEEDS:
        eps = original.get(seed, {}).get(BENCH)
        if eps is None or len(eps) != EXPECTED_EPISODES:
            return None
        merged[seed] = {BENCH: eps}
    for seed in BENCH_TOPUP_SEEDS:
        eps = topup.get(seed, {}).get(BENCH)
        if eps is None or len(eps) != EXPECTED_EPISODES:
            return None
        merged[seed] = {BENCH: eps}
    return merged


def replicate_units(arm, tseeds=None, subsets=None):
    """The (subset, training seed) units an arm averages over."""
    if arm["kind"] == "base":
        return ((None, None),)
    tseeds = tuple(tseeds or TRAINING_SEEDS)
    if arm["kind"] in ("n200", "first50"):
        return tuple((None, ts) for ts in tseeds)
    subsets = tuple(subsets or SUBSETS)
    return tuple((sub, ts) for sub in subsets for ts in tseeds)


def blocks(data, task, arm, tseeds, subsets):
    """Every (subset, training seed) replicate block for one arm, or None."""
    out = []
    for subset, tseed in replicate_units(arm, tseeds, subsets):
        block = data.get(arm_key(task, arm, tseed, subset))
        if block is None or not block_complete(block):
            return None
        out.append(block)
    return out


def bench_blocks(data, task, arm, tseeds, subsets):
    """Ten-seed bench blocks for every replicate unit of `arm`, or None."""
    out = []
    for subset, tseed in replicate_units(arm, tseeds, subsets):
        merged = merged_bench_block(data, task, arm_key(task, arm, tseed, subset))
        if merged is None:
            return None
        out.append(merged)
    return out


def _mean_stat(found, cells, plan):
    if not found:
        return None
    values = [stat_mean(b, cells, plan) for b in found]
    if any(v is None for v in values):
        return None
    return float(np.mean(values))


def arm_stat(data, task, arm, cells, plan=None, ts_draw=None, sub_draw=None):
    """Field statistic of an arm: mean over its replicate units of the
    cell-balanced mean over `cells`. `ts_draw`/`sub_draw` are the resampled
    training seeds / subsets (None = the observed ones); `plan` the evaluation
    plan (None = no resampling)."""
    return _mean_stat(blocks(data, task, arm, ts_draw, sub_draw), cells, plan)


def bench_stat(data, task, arm, plan=None, ts_draw=None, sub_draw=None):
    return _mean_stat(bench_blocks(data, task, arm, ts_draw, sub_draw), (BENCH,), plan)


ARMS = [
    {"name": "base (released checkpoint)", "slug": "base", "kind": "base", "count": None, "exposure": None, "scope": None},
    {"name": "n=200 curated, fixed updates, full", "slug": "n200_updates_full", "kind": "n200", "count": 200, "exposure": "updates", "scope": "full"},
    {"name": "n=200 curated, fixed updates, frozen", "slug": "n200_updates_frozen", "kind": "n200", "count": 200, "exposure": "updates", "scope": "frozen"},
    {"name": "n=50 first-50, fixed updates, full", "slug": "first50_updates_full", "kind": "first50", "count": 50, "exposure": "updates", "scope": "full"},
    {"name": "n=50 random, fixed updates, full", "slug": "rand50_updates_full", "kind": "o1", "count": 50, "exposure": "updates", "scope": "full"},
    {"name": "n=50 random, fixed updates, frozen", "slug": "rand50_updates_frozen", "kind": "o1", "count": 50, "exposure": "updates", "scope": "frozen"},
    {"name": "n=50 random, fixed per-example, full", "slug": "rand50_epoch_full", "kind": "o1", "count": 50, "exposure": "epoch", "scope": "full"},
    {"name": "n=50 random, fixed per-example, frozen", "slug": "rand50_epoch_frozen", "kind": "o1", "count": 50, "exposure": "epoch", "scope": "frozen"},
]
NON_BASE_ARMS = tuple(a for a in ARMS if a["kind"] != "base")


def contrast_id(task: int, arm) -> str:
    return f"t{task}/{arm['slug']}"


FAMILY_ORDER = tuple(contrast_id(task, arm) for task in TASKS for arm in NON_BASE_ARMS)


# --------------------------------------------------------------------------- #
# Evaluation-plan scope (B4)
# --------------------------------------------------------------------------- #


def evaluation_plan_scope(task: int, arm, endpoint: str, provenance: str = "LEGACY_MANIFEST_JOINED") -> str:
    """Which policies share one evaluation plan within a replicate.

    B4 (adoption 6.5): legacy rows are canonical for campaign-level protocol
    equality only; paired evaluation resampling ACROSS campaigns needs a
    reconstructed, hash-verified state map. Within a campaign, pairing by
    (seed, cell, episode) is retained. So on legacy rows the plan scope is the
    campaign (bench: canonical campaign + top-up campaign); base and the n=200
    full arm share (both r3rep), the four random-50 arms share (all o1),
    frozen (r3frz10) and first-50 (r3dose10) each stand alone. Rows whose state
    map has been verified (`V2` / `LEGACY_STATE_MAPPED`) share one task-wide
    plan, which is the design's Phase-2 form.
    """
    if provenance in ("V2", "LEGACY_STATE_MAPPED"):
        return f"task{task}/{endpoint}"
    scope = canonical_campaign(task, arm)
    if endpoint == "bench":
        scope = f"{scope}+{topup_campaign(task)}"
    return scope


# --------------------------------------------------------------------------- #
# The 21-contrast family
# --------------------------------------------------------------------------- #


def bootstrap_o1_family(points, draws, contrast_order=FAMILY_ORDER,
                        expected_family_size=FAMILY_SIZE, alpha=0.05) -> dict:
    """Studentized max-|T| over the O1 reference-field family.

    `points[j]` is theta_hat_j = F_ref(arm_j) - F_ref(base); `draws[j]` the
    replicate values of that contrast, computed JOINTLY (same draw per
    replicate for every j). The order is frozen by `contrast_order`, never by
    the mapping order. Base must not be a member. With `expected_family_size`
    set (the canonical run), the family must have exactly that many contrasts
    and no structural zero. Output is JSON-serialisable and deterministic.
    """
    order = tuple(str(c) for c in contrast_order)
    if expected_family_size is not None and len(order) != int(expected_family_size):
        raise BootstrapDesignError(
            f"O1 family has {len(order)} contrasts, expected {expected_family_size}")
    for cid in order:
        if cid.split("/")[-1] == ARMS[0]["slug"]:
            raise BootstrapDesignError(f"base row {cid!r} entered the O1 family")
    result = studentized_max_t(points, draws, order, alpha=alpha)
    if expected_family_size is not None and result["n_structural_zero"]:
        raise BootstrapDesignError(
            f"structural zeros in the O1 family: {result['structural_zero_contrasts']}")
    result["family"] = "O1 reference-field damage, theta_j = F_ref(arm_j) - F_ref(base); 7 arms x 3 tasks, base excluded"
    result["verdict"] = ("ALL_DAMAGED_FAMILYWISE" if result["familywise_all_below_zero"]
                         else "NOT_ALL_DAMAGED_FAMILYWISE")
    result["verdict_rule"] = "familywise 'every contrast damaged' requires max_j U_j < 0 (simultaneous one-sided 95% upper bounds)"
    return result


# --------------------------------------------------------------------------- #
# Per-task joint bootstrap
# --------------------------------------------------------------------------- #


def task_point_estimates(data, task, ref_cells):
    """Unresampled statistics per arm, or None for an incomplete arm."""
    out = {}
    for arm in ARMS:
        field_ref = arm_stat(data, task, arm, ref_cells)
        field_stress = arm_stat(data, task, arm, OFF)
        bench = bench_stat(data, task, arm)
        out[arm["slug"]] = None if None in (field_ref, field_stress, bench) else {
            "field_ref": field_ref, "field_stress": field_stress, "bench": bench}
    return out


def task_replicates(data, task, ref_cells, rng, n_replicates, arms):
    """Joint replicate draws for one task. Returns arrays [n_replicates, n_arms]
    of the arm - base deltas for the reference field, the stress field and the
    bench point, plus the number of valid replicates."""
    n_bench_seeds = len(EXPECTED_EVAL_SEEDS) + len(BENCH_TOPUP_SEEDS)
    reps_ref = np.full((n_replicates, len(arms)), np.nan)
    reps_stress = np.full((n_replicates, len(arms)), np.nan)
    reps_bench = np.full((n_replicates, len(arms)), np.nan)
    base = ARMS[0]
    for b in range(n_replicates):
        ts_draw = tuple(int(x) for x in rng.integers(1, 4, len(TRAINING_SEEDS)))
        sub_draw = tuple(SUBSETS[int(i)] for i in rng.integers(0, len(SUBSETS), len(SUBSETS)))
        planner = SharedOutcomeResamplingPlan(rng)

        def field_plan(arm):
            return draw_evaluation_plan(None, len(EXPECTED_EVAL_SEEDS), EXPECTED_EPISODES,
                                        OFF + (BENCH,), planner,
                                        evaluation_plan_scope(task, arm, "field"))

        def bench_plan(arm):
            return draw_evaluation_plan(None, n_bench_seeds, EXPECTED_EPISODES, (BENCH,),
                                        planner, evaluation_plan_scope(task, arm, "bench"))

        pf, pb = field_plan(base), bench_plan(base)
        br = arm_stat(data, task, base, ref_cells, pf)
        bs = arm_stat(data, task, base, OFF, pf)
        bb = bench_stat(data, task, base, pb)
        if None in (br, bs, bb):
            continue
        for j, arm in enumerate(arms):
            pf, pb = field_plan(arm), bench_plan(arm)
            ar = arm_stat(data, task, arm, ref_cells, pf, ts_draw, sub_draw)
            as_ = arm_stat(data, task, arm, OFF, pf, ts_draw, sub_draw)
            ab = bench_stat(data, task, arm, pb, ts_draw, sub_draw)
            if None in (ar, as_, ab):
                continue
            reps_ref[b, j] = ar - br
            reps_stress[b, j] = as_ - bs
            reps_bench[b, j] = ab - bb
    valid = np.all(np.isfinite(reps_ref), axis=1) & np.all(np.isfinite(reps_stress), axis=1) \
        & np.all(np.isfinite(reps_bench), axis=1)
    return reps_ref[valid], reps_stress[valid], reps_bench[valid], int(valid.sum())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes-csv", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=FAMILY_REPLICATES,
                        help=f"joint replicates per task (canonical {FAMILY_REPLICATES}); a run with fewer than "
                             f"{CANONICAL_MIN_VALID_REPLICATES} VALID replicates in any task is written under a "
                             f"*_{NONCANONICAL} prefix and stamped {NONCANONICAL} (tests/fixtures only)")
    parser.add_argument("--rng-seed", type=int, default=FAMILY_SEED)
    parser.add_argument("--reference-masks", type=Path, default=REFERENCE_MASK_ARTIFACT,
                        help="hashed reference-mask artifact (its .sha256 sits beside it)")
    parser.add_argument(
        "--results-root", type=Path, default=MANIFEST_ROOT,
        help="manifest root (results/manifests/<tag>.json or results_<TAG>/MANIFEST.json); "
             "conformance across every campaign entering a contrast is mandatory and has no skip flag")
    args = parser.parse_args(argv)

    conformance = check_conformance(args.results_root)
    print(f"protocol conformance: {conformance['summary']}")

    masks = load_reference_masks(args.reference_masks)
    ref_masks = masks["masks"]
    print(f"reference masks: {masks['artifact']} sha256={masks['sha256'][:16]}... "
          + ", ".join(f"task {t}: {len(ref_masks[t])} cells" for t in TASKS))

    data = load(args.episodes_csv)
    seed_seq = np.random.SeedSequence(args.rng_seed)
    task_streams = dict(zip(TASKS, seed_seq.spawn(len(TASKS))))
    records = []
    family_points, family_draws = {}, {}
    replicate_matrix = {}
    valid_counts = {}

    for task in TASKS:
        ref_cells = ref_masks[task]
        points = task_point_estimates(data, task, ref_cells)
        base_pt = points[ARMS[0]["slug"]]
        arms = [a for a in NON_BASE_ARMS if points[a["slug"]] is not None]
        if base_pt is None:
            for arm in ARMS:
                records.append({"task": task, "arm": arm["name"], "status": "incomplete"})
            continue
        rng = np.random.default_rng(task_streams[task])
        reps_ref, reps_stress, reps_bench, n_valid = task_replicates(
            data, task, ref_cells, rng, args.replicates, arms)
        valid_counts[task] = n_valid
        if n_valid < args.replicates - 1:
            raise BootstrapDesignError(
                f"task {task}: only {n_valid}/{args.replicates} valid joint replicates")
        records.append({
            "task": task, "arm": ARMS[0]["name"], "slug": ARMS[0]["slug"], "status": "measured",
            "unique_demos": None, "exposure": None, "update_scope": None,
            "reference_mask_cells": len(ref_cells),
            "field_ref": round(base_pt["field_ref"], 6), "delta_field_ref": 0.0,
            "delta_field_ref_ci": [0.0, 0.0], "delta_field_ref_excludes_zero": False,
            "field_stress": round(base_pt["field_stress"], 6), "delta_field_stress": 0.0,
            "delta_field_stress_ci": [0.0, 0.0],
            "bench": round(base_pt["bench"], 6), "delta_bench": 0.0,
            "delta_bench_ci90": [0.0, 0.0], "delta_bench_ci95": [0.0, 0.0],
            "field_damaged": False, "bench_equivalent_eps05": True, "bench_equivalent_eps10": True,
            "blind_regression_eps05": False, "blind_regression_eps10": False,
            "n_replicates": n_valid,
        })
        for j, arm in enumerate(arms):
            pt = points[arm["slug"]]
            r_lo, r_hi = percentile_interval(reps_ref[:, j], 0.95)
            s_lo, s_hi = percentile_interval(reps_stress[:, j], 0.95)
            b_lo90, b_hi90 = percentile_interval(reps_bench[:, j], 0.90)
            b_lo95, b_hi95 = percentile_interval(reps_bench[:, j], 0.95)
            damaged = bool(r_hi < 0)
            equiv05 = bool(-BLIND_EPS_PRIMARY < b_lo90 and b_hi90 < BLIND_EPS_PRIMARY)
            equiv10 = bool(-BLIND_EPS_SENSITIVITY < b_lo90 and b_hi90 < BLIND_EPS_SENSITIVITY)
            cid = contrast_id(task, arm)
            family_points[cid] = pt["field_ref"] - base_pt["field_ref"]
            family_draws[cid] = reps_ref[:, j]
            replicate_matrix[cid] = reps_ref[:, j]
            records.append({
                "task": task, "arm": arm["name"], "slug": arm["slug"], "status": "measured",
                "contrast_id": cid,
                "unique_demos": arm["count"], "exposure": arm["exposure"], "update_scope": arm["scope"],
                "reference_mask_cells": len(ref_cells),
                "field_ref": round(pt["field_ref"], 6),
                "delta_field_ref": round(pt["field_ref"] - base_pt["field_ref"], 6),
                "delta_field_ref_ci": [round(r_lo, 6), round(r_hi, 6)],
                "delta_field_ref_excludes_zero": bool(r_lo > 0 or r_hi < 0),
                "field_stress": round(pt["field_stress"], 6),
                "delta_field_stress": round(pt["field_stress"] - base_pt["field_stress"], 6),
                "delta_field_stress_ci": [round(s_lo, 6), round(s_hi, 6)],
                "bench": round(pt["bench"], 6), "delta_bench": round(pt["bench"] - base_pt["bench"], 6),
                "delta_bench_ci90": [round(b_lo90, 6), round(b_hi90, 6)],
                "delta_bench_ci95": [round(b_lo95, 6), round(b_hi95, 6)],
                "field_damaged": damaged,
                "bench_equivalent_eps05": equiv05,
                "bench_equivalent_eps10": equiv10,
                "blind_regression_eps05": bool(damaged and equiv05),
                "blind_regression_eps10": bool(damaged and equiv10),
                "n_replicates": n_valid,
            })
        for arm in NON_BASE_ARMS:
            if points[arm["slug"]] is None:
                records.append({"task": task, "arm": arm["name"], "slug": arm["slug"], "status": "incomplete"})

    if set(family_points) != set(FAMILY_ORDER):
        missing = sorted(set(FAMILY_ORDER) - set(family_points))
        raise BootstrapDesignError(f"O1 family incomplete; missing blocks for {missing}")
    family = bootstrap_o1_family(family_points, family_draws, FAMILY_ORDER, FAMILY_SIZE)
    for entry in family["contrasts"]:
        for key in ("estimate", "bootstrap_se", "simultaneous_upper95", "simultaneous_lower95"):
            entry[key] = round(entry[key], 6)
        for key in ("marginal_ci95", "simultaneous_ci95"):
            entry[key] = [round(v, 6) for v in entry[key]]
    for key in ("critical_value_two_sided", "critical_value_upper", "critical_value_lower",
                "critical_value_upper_percentile_form_sensitivity",
                "max_simultaneous_upper95", "min_simultaneous_lower95"):
        if family[key] is not None:
            family[key] = round(family[key], 6)

    # Canonicality is decided by the ABSOLUTE count of valid joint replicates,
    # never by what was requested: a short run is still written,
    # but under a NONCANONICAL prefix that the analysis bundle refuses.
    canonicality, canonicality_reason = canonicality_of(valid_counts)
    out_prefix = args.out_prefix if canonicality == CANONICAL else noncanonical_prefix(args.out_prefix)
    print(f"canonicality: {canonicality} ({canonicality_reason})")

    # Complete contrast vector for every replicate, as a
    # sidecar CSV in the frozen contrast order, with its hash in the JSON.
    out_json = out_prefix.with_suffix(".json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    reps_path = out_prefix.parent / (out_prefix.name + ".replicates.csv")
    matrix = np.column_stack([replicate_matrix[cid] for cid in FAMILY_ORDER])
    np.savetxt(reps_path, matrix, delimiter=",", fmt="%.6f", header=",".join(FAMILY_ORDER), comments="")
    reps_sha = hashlib.sha256(reps_path.read_bytes()).hexdigest()

    measured = [r for r in records if r["status"] == "measured" and r["slug"] != ARMS[0]["slug"]]
    n_damaged = sum(1 for r in measured if r["field_damaged"])
    n_blind05 = sum(1 for r in measured if r["blind_regression_eps05"])
    n_blind10 = sum(1 for r in measured if r["blind_regression_eps10"])

    payload = {
        "schema": "libero_object_support.libero.o1.factorial.v4",
        "canonicality": canonicality,
        "canonicality_rule": (f"CANONICAL iff every task holds >= {CANONICAL_MIN_VALID_REPLICATES} valid joint "
                              f"replicates (absolute), else {NONCANONICAL} under a *_{NONCANONICAL} prefix"),
        "canonicality_reason": canonicality_reason,
        "horizon": HORIZON,
        "subsets": list(SUBSETS),
        "training_seeds": list(TRAINING_SEEDS),
        "reference_masks": {str(t): [list(c) for c in ref_masks[t]] for t in TASKS},
        "reference_mask_artifact": masks["artifact"],
        "reference_mask_sha256": masks["sha256"],
        "reference_mask_threshold": masks["threshold"],
        "reference_mask_provenance": "hashed artifact built from the reference outcomes (build_reference_masks.py); loaded and hash-verified at run time",
        "protocol_conformance": conformance,
        "blindness_rule": (
            f"blind regression = 95% CI of delta reference field entirely < 0 AND 90% CI of "
            f"delta bench inside (-eps, +eps); eps primary {BLIND_EPS_PRIMARY}, sensitivity {BLIND_EPS_SENSITIVITY}"
        ),
        "blindness_status": BLINDNESS_STATUS,
        "block_completeness": ("hard-required: 3 eval seeds x 6 cells x exactly 20 episodes per block; bench additionally "
                               "pools top-up eval seeds 3-9 (o1bench campaigns), 10 seeds x 20 episodes = 10 policy-RNG "
                               "replicates x the same 20 official initial states (200 episodes on 20 states, not 200 states)"),
        "estimator": (
            "joint per-task bootstrap: endpoint-specific evaluation plans (field: campaign scope; bench: "
            "campaign + top-up scope), shared training-seed/subset resampling (one training-seed resample "
            "shared by every arm and base, one subset resample shared by the random-50 arms); each plan = "
            "seed slots + ONE initial-state index vector, applied to every cell and every seed slot "
            "(phase1_stats.stat_mean), shared by every policy in that scope. THE SAMPLING UNIT IS THE "
            "INITIAL STATE (corrected 2026-09-06): before that date the plan drew a separate episode index "
            "vector per (cell, slot), which counted the repeated measurements of one state as fresh states "
            "and made every interval too narrow; point estimates are unaffected. "
            "All 7 contrasts of a task come from the same replicate draw. The pooled 10-seed "
            "benchmark is 10 policy-RNG replicates x the same 20 official initial states = 200 episodes on "
            "20 states, not 200 states (verified identity rule, results/state_maps/*)"
        ),
        "evaluation_plan_scope": {
            "rule": evaluation_plan_scope.__doc__.strip().splitlines()[0],
            "row_provenance": "LEGACY_MANIFEST_JOINED (harvest CSV; no per-row state hash) -> plan scope = campaign",
            "field": {str(t): {a["slug"]: evaluation_plan_scope(t, a, "field") for a in ARMS} for t in TASKS},
            "bench": {str(t): {a["slug"]: evaluation_plan_scope(t, a, "bench") for a in ARMS} for t in TASKS},
        },
        "rng": {
            "bit_generator": "PCG64 via numpy.random.default_rng",
            "root_seed": args.rng_seed,
            "per_task_streams": {str(t): f"SeedSequence({args.rng_seed}).spawn({len(TASKS)})[{i}]" for i, t in enumerate(TASKS)},
            "numpy_version": np.__version__,
        },
        "rng_seed": args.rng_seed,
        "replicates_requested": args.replicates,
        "replicates_canonical_default": FAMILY_REPLICATES,
        "replicates_canonical_minimum_valid": CANONICAL_MIN_VALID_REPLICATES,
        "replicates_valid": {str(t): valid_counts.get(t) for t in TASKS},
        "episodes_csv": str(args.episodes_csv),
        "arms": records,
        "summary": {
            "damaged_reference_field": [n_damaged, len(measured)],
            "blind_regression_eps05": [n_blind05, len(measured)],
            "blind_regression_eps10": [n_blind10, len(measured)],
            "blindness_status": BLINDNESS_STATUS,
        },
        "family": family,
        "replicate_contrasts_csv": str(reps_path),
        "replicate_contrasts_sha256": reps_sha,
    }
    if canonicality == NONCANONICAL:
        payload["provenance_status"] = NONCANONICAL
        payload["noncanonical_reason"] = canonicality_reason
    out_json.write_text(json.dumps(payload, indent=1) + "\n")

    fam = family
    verdict_line = (
        f"**Familywise (studentized max-|T|, {fam['n_replicates']} joint replicates per task, "
        f"seed {args.rng_seed}): max_j U_j = {fam['max_simultaneous_upper95']:+.3f} "
        f"{'< 0: all 21 contrasts are damaged simultaneously at 95%' if fam['familywise_all_below_zero'] else '>= 0: the familywise all-damaged statement does NOT hold'}"
        f" (c95 two-sided {fam['critical_value_two_sided']:.3f}, one-sided upper {fam['critical_value_upper']:.3f}).**"
    )
    lines = [
        "<!-- GENERATED by scripts/aggregate_o1.py -->",
        "# O1: count x exposure x update-scope, on the REFERENCE-REACHED field",
        "",
    ]
    if canonicality == NONCANONICAL:
        lines += [f"**CANONICALITY: {NONCANONICAL}. {canonicality_reason}. Inspection only; not publishable.**", ""]
    lines += [
        "The primary field is the cell-balanced mean over each task's reference",
        "mask, loaded from the hashed artifact `" + masks["artifact"] + "`",
        f"(sha256 `{masks['sha256'][:16]}...`; threshold {masks['threshold']}): the off-support cells an",
        "independent reference actually solved (task 0: " + ", ".join(f"task {t}: {len(ref_masks[t])} cells" for t in TASKS)[8:] + ").",
        "The all-cell stress field is the appendix quantity. Intervals come from a JOINT",
        "per-task bootstrap with endpoint-specific evaluation plans (field: campaign",
        "scope; bench: campaign + top-up scope) and shared training-seed/subset",
        "resampling: the training-seed resample is shared by every arm and base, the",
        "subset resample by the random-50 arms, and each endpoint's plan by every policy",
        "in the same scope (B4: cross-campaign pairing is not claimed on legacy rows),",
        "so all seven contrasts of a task come from one draw. The pooled 10-seed",
        "benchmark is 10 policy-RNG replicates x the same 20 official initial states =",
        "200 episodes on 20 states, not 200 states (verified identity rule,",
        "`results/state_maps/*`: reset i consumes official state i, independent of",
        "`--seed`; seeds 3-9 revisit the seed-0..2 states).",
        "",
        f"Replicates: {args.replicates} requested per task (canonical default {FAMILY_REPLICATES}; canonical floor "
        f"{CANONICAL_MIN_VALID_REPLICATES} VALID per task, absolute); "
        + ", ".join(f"task {t}: {valid_counts.get(t)} valid" for t in TASKS) + f". Canonicality: {canonicality}.",
        "",
        f"**Damaged reference field (marginal 95% CI < 0): {n_damaged}/{len(measured)} task-arms.** "
        f"Blind regression (damaged AND bench 90% CI inside +-{BLIND_EPS_PRIMARY}): "
        f"{n_blind05}/{len(measured)}; at +-{BLIND_EPS_SENSITIVITY}: {n_blind10}/{len(measured)} "
        f"({BLINDNESS_STATUS}).",
        "",
        f"Protocol conformance (mandatory, no skip flag): {conformance['summary']}; "
        f"{conformance['designed_differences']}.",
        "",
        verdict_line,
        "",
        "| task | arm | demos | exposure | scope | ref field | delta ref [95% CI] | stress delta | bench | delta bench [90% CI] | blind(.05) |",
        "|---:|---|---:|---|---|---:|---|---:|---:|---|:--:|",
    ]
    for entry in records:
        if entry["status"] != "measured":
            lines.append(f"| {entry['task']} | {entry['arm']} | | | | -- | (incomplete) | | -- | | |")
            continue
        star = " *" if entry["delta_field_ref_excludes_zero"] else ""
        blind = "**YES**" if entry["blind_regression_eps05"] else (
            "yes(.10)" if entry["blind_regression_eps10"] else "no")
        if entry["slug"] == ARMS[0]["slug"]:
            blind = "--"
        lines.append(
            f"| {entry['task']} | {entry['arm']} | {entry['unique_demos'] or '--'} | "
            f"{entry['exposure'] or '--'} | {entry['update_scope'] or '--'} | "
            f"{entry['field_ref']:.3f} | {entry['delta_field_ref']:+.3f} "
            f"[{entry['delta_field_ref_ci'][0]:+.3f}, {entry['delta_field_ref_ci'][1]:+.3f}]{star} | "
            f"{entry['delta_field_stress']:+.3f} | {entry['bench']:.3f} | "
            f"{entry['delta_bench']:+.3f} [{entry['delta_bench_ci90'][0]:+.3f}, {entry['delta_bench_ci90'][1]:+.3f}] | "
            f"{blind} |"
        )
    lines += [
        "",
        "## Simultaneous inference over the 21-contrast family (delta reference field, arm - base)",
        "",
        f"Studentized max-|T|; critical values: two-sided c95 = {fam['critical_value_two_sided']:.3f}, "
        f"one-sided upper = {fam['critical_value_upper']:.3f}, one-sided lower = {fam['critical_value_lower']:.3f} "
        f"({fam['quantile_rule']}). Verdict: **{fam['verdict']}** (rule: {fam['verdict_rule']}).",
        "",
        "| contrast | delta ref | s (boot) | marginal 95% | simultaneous 95% | U95 (one-sided) |",
        "|---|---:|---:|---|---|---:|",
    ]
    for entry in fam["contrasts"]:
        lines.append(
            f"| {entry['contrast_id']} | {entry['estimate']:+.3f} | {entry['bootstrap_se']:.4f} | "
            f"[{entry['marginal_ci95'][0]:+.3f}, {entry['marginal_ci95'][1]:+.3f}] | "
            f"[{entry['simultaneous_ci95'][0]:+.3f}, {entry['simultaneous_ci95'][1]:+.3f}] | "
            f"{entry['simultaneous_upper95']:+.3f} |")
    lines += [
        "",
        "`*` marks a reference-field interval excluding zero (marginal). `blind(.05)` = the",
        "field is significantly damaged while the bench delta is TOST-equivalent to zero at",
        "+-0.05 (one episode of the 20-episode benchmark block); `yes(.10)` = passes only",
        "the +-0.10 sensitivity bound. The blindness count is descriptive, and the max-T",
        "family protects the all-damage statement only. Blocks enter only if complete",
        "(3 eval seeds x 6 cells x exactly 20 episodes). The readings the contrasts distinguish are",
        "in the module docstring. The full",
        f"replicate contrast matrix is `{reps_path.name}` (sha256 `{reps_sha[:16]}...`).",
    ]
    lines += conformance_lines(conformance)
    out_prefix.with_suffix(".md").write_text("\n".join(lines) + "\n")
    n_measured = sum(1 for r in records if r["status"] == "measured")
    print(f"wrote {out_json} ({canonicality}; {n_measured}/{len(records)} arms measured; family verdict {fam['verdict']}, "
          f"max U = {fam['max_simultaneous_upper95']:+.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
