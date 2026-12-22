#!/usr/bin/env python3
"""The same initial-state-clustered inversion analysis over the five-policy support panel.

The registered analysis of 2026-09-06 covers the four ranked policies the support field was measured
on at the time. X-VLA was measured afterwards, on the same ten tasks, the same six cells, the same
three evaluation seeds and the same fixed tau=0.75 reference masks, so its rows belong to the same
design and the question a reader asks of the four-policy result -- whether the fifth policy would
have produced a surviving inversion -- is answerable without new rollouts.

Two things had to be recovered rather than assumed. The X-VLA lane banked one success rate per
(task, seed, cell), and the clustered analysis needs the twenty per-episode outcomes behind each
rate, because the whole point of the registered unit is that one initial state measured under three
evaluation seeds is one cluster and not three independent draws. Those outcomes were printed by the
evaluation itself and are recovered from the campaign logs by `harvest_xvla_episodes.py`; every
recovered block is required to average to the rate the paper already reports, and the loader here
checks it again against the canonical matrices.

This is an extension of a registered analysis, not the registered analysis. Enlarging the family
from 60 to 100 contrasts widens both max-|T| intervals and Holm thresholds for the original 60, so
the four-policy verdicts in `inversion_multiplicity_2026-09-06.json` remain the registered result
and this file is reported beside it. The bootstrap draws are per task and do not depend on how many
policies are in the stack, so every replicate applies the identical state and seed-slot draw to the
original four.

Writes `*_2026-09-06_xvla.*` beside the registered outputs, leaving those untouched.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

import certification_data as cd
import make_inversion_familywise as fw
import make_multitask_certification_table as mt
import make_multitask_sensitivity as ms
import make_state_cluster_inversion as sc

NAME = "X-VLA"
TOKEN = "ckpts/xvla"
SLUG = "xvla"
ROW = re.compile(
    r"task=(\d+)\s+policy=(\S+)\s+seed=(\d+)\s+dx=(\S+)\s+dy=(\S+)\s*\|\s*"
    r"success=([\d.]+)\s*\|\s*exit=(-?\d+)"
)


class XvlaExtensionError(RuntimeError):
    pass


def load_rate_matrices(path: Path) -> dict[str, np.ndarray]:
    """One seeds x cells matrix per task, from the banked X-VLA rows.

    A row banked twice by two passes of the sweep is the same evaluation, so the first record is
    kept rather than averaged, which is the rule the rest of the campaign folds repeats by.
    """
    cells = list(cd.CANONICAL_CELLS)
    seeds = list(cd.SEEDS)
    seen: dict[tuple[int, int, tuple[float, float]], float] = {}
    for line in Path(path).read_text().splitlines():
        m = ROW.search(line)
        if not m or SLUG not in m.group(2):
            continue
        if int(m.group(7)) != 0:
            continue
        cell = (round(float(m.group(4)), 10), round(float(m.group(5)), 10))
        if cell not in cells:
            raise XvlaExtensionError("non-canonical cell %s" % (cell,))
        key = (int(m.group(1)), int(m.group(3)), cell)
        seen.setdefault(key, float(m.group(6)))
    out = {}
    for task in mt.TASK_IDS:
        matrix = np.full((len(seeds), len(cells)), np.nan)
        for si, seed in enumerate(seeds):
            for ci, cell in enumerate(cells):
                if (task, seed, cell) not in seen:
                    raise XvlaExtensionError(
                        "task %d seed %d cell %s missing from the banked rows" % (task, seed, cell)
                    )
                matrix[si, ci] = seen[(task, seed, cell)]
        out[str(task)] = matrix
    return out


def combined_episode_file(canonical: Path, extra: Path, target: Path) -> Path:
    """One episode file holding the canonical rows and the recovered X-VLA rows."""
    fields = list(sc.REQUIRED_COLUMNS)
    rows = []
    for source in (canonical, extra):
        with Path(source).open(newline="") as handle:
            reader = csv.DictReader(handle)
            missing = [f for f in fields if f not in (reader.fieldnames or [])]
            if missing:
                raise XvlaExtensionError("%s lacks columns %s" % (source, missing))
            rows.extend({f: r[f] for f in fields} for r in reader)
    with Path(target).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return target


def register_policy() -> None:
    """Teach every module in the chain about the fifth ranked policy.

    The canonical tuples are read as module globals by the functions this script calls, so they are
    rebound here rather than edited in place: a run without this wrapper still parses, validates and
    reports exactly the four-policy design.
    """
    order = tuple(cd.POLICY_ORDER) + (NAME,)
    ranked = tuple(fw.RANKED_POLICIES) + (NAME,)
    for module in (cd, mt, ms, sc):
        if hasattr(module, "POLICY_ORDER"):
            module.POLICY_ORDER = order
    for module in (fw, sc):
        module.RANKED_POLICIES = ranked
    fw._POLICY_SLUG[NAME] = SLUG
    cd.POLICY_NAMES[TOKEN] = NAME
    mt.POLICY_ALIASES[TOKEN] = NAME
    sc.LATEX_POLICY[NAME] = r"\textsc{X-VLA}" if NAME not in sc.LATEX_POLICY else sc.LATEX_POLICY[NAME]
    sc.LATEX_POLICY_TEXT[NAME] = "X-VLA"


def splice(source: dict, rates: dict[str, np.ndarray], rows_path: Path) -> dict:
    """Add the X-VLA seed x cell matrices to a canonically loaded source record."""
    for task in mt.TASK_IDS:
        source["matrices"][str(task)][NAME] = rates[str(task)]
    added = len(cd.SEEDS) * len(cd.CANONICAL_CELLS)
    meta = source["metadata"]
    for task in mt.TASK_IDS:
        meta["accepted_rows"]["task%d" % task] += added
    meta["accepted_rows"]["total"] += added * len(mt.TASK_IDS)
    meta["input_sha256s"][Path(rows_path).name] = cd.sha256_file(Path(rows_path))
    meta["extension"] = {
        "policy": NAME,
        "rows_file": Path(rows_path).name,
        "registered_analysis": sc.SHIPPED_FAMILYWISE,
        "note": (
            "X-VLA was measured after the registered four-policy analysis, on the same tasks, "
            "cells, seeds and reference masks. Enlarging the family widens the correction for "
            "every contrast, so the registered four-policy result stands as reported and this "
            "record is an extension of it."
        ),
    }
    return source


def compare_shared(registered: dict, extended: dict) -> dict:
    """What the registered 60 contrasts look like inside the larger family."""
    if registered is None:
        return {"available": False}
    before = {row["id"]: row for row in registered["contrasts"]}
    rows, moved, drift = [], [], []
    for row in extended["contrasts"]:
        prior = before.get(row["id"])
        if prior is None:
            continue
        for side in ("bench", "reference_reached_field"):
            if prior[side]["point_estimate"] != row[side]["point_estimate"]:
                drift.append("%s %s" % (row["id"], side))
        widened = {
            side: (
                row[side]["simultaneous_ci_95"][1] - row[side]["simultaneous_ci_95"][0]
            )
            - (
                prior[side]["simultaneous_ci_95"][1] - prior[side]["simultaneous_ci_95"][0]
            )
            for side in ("bench", "reference_reached_field")
        }
        if prior["familywise_survives"] != row["familywise_survives"]:
            moved.append(row["id"])
        rows.append(
            {
                "id": row["id"],
                "bench_ci_width_change": round(widened["bench"], 6),
                "field_ci_width_change": round(widened["reference_reached_field"], 6),
                "familywise_survives_registered": prior["familywise_survives"],
                "familywise_survives_extended": row["familywise_survives"],
            }
        )
    if drift:
        raise XvlaExtensionError(
            "point estimates moved on the shared contrasts: %s" % ", ".join(drift[:5])
        )
    return {
        "available": True,
        "shared_contrasts": len(rows),
        "point_estimates_identical": True,
        "verdict_changes": moved,
        "max_bench_ci_widening": max((r["bench_ci_width_change"] for r in rows), default=0.0),
        "max_field_ci_widening": max((r["field_ci_width_change"] for r in rows), default=0.0),
        "rows": rows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=sc.RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=sc.RESULTS_DIR)
    parser.add_argument("--xvla-rows", type=Path, default=None)
    parser.add_argument("--xvla-episodes", type=Path, default=None)
    parser.add_argument("--episodes", type=Path, default=None)
    parser.add_argument(
        "--bootstrap-replicates", type=int, default=sc.DEFAULT_BOOTSTRAP_REPLICATES
    )
    parser.add_argument("--bootstrap-seed", type=int, default=sc.DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--registered", type=Path, default=None,
                        help="the four-policy state-cluster record to compare the shared contrasts with "
                             "(default: <results-dir>/inversion_multiplicity_%s.json)" % sc.OUTPUT_DATE)
    args = parser.parse_args(argv)

    rows_path = args.xvla_rows or args.results_dir / "xvla_support_rows.txt"
    episodes_extra = args.xvla_episodes or args.results_dir / "xvla_episodes.csv"
    episodes_canonical = args.episodes or args.results_dir / sc.DEFAULT_EPISODES_FILENAME
    for path in (rows_path, episodes_extra, episodes_canonical):
        if not Path(path).exists():
            raise SystemExit("missing input: %s" % path)

    rates = load_rate_matrices(rows_path)
    # The canonical record is parsed and completeness-checked under the four-policy design it was
    # written for; the fifth policy is registered only afterwards, so the raw files are still held
    # to exactly the contract they were banked under.
    task_paths = mt.default_multitask_paths(args.results_dir)
    source = ms._load_sources(cd.default_input_paths(args.results_dir), task_paths)
    register_policy()
    source = splice(source, rates, rows_path)

    with tempfile.TemporaryDirectory() as tmp:
        merged = combined_episode_file(
            episodes_canonical, episodes_extra, Path(tmp) / "episodes_with_xvla.csv"
        )
        tensor_info = sc.load_episode_tensors(merged, source)
        # The merged file lives only for this run, so the record names the two inputs it was
        # built from instead of a path a reader cannot open.
        tensor_info["episodes_path"] = "%s + %s" % (
            Path(episodes_canonical).name,
            Path(episodes_extra).name,
        )
        tensor_info["episodes_sha256"] = "%s + %s" % (
            cd.sha256_file(Path(episodes_canonical)),
            cd.sha256_file(Path(episodes_extra)),
        )
        payloads = sc.build_payloads(
            source,
            tensor_info,
            args.bootstrap_replicates,
            args.bootstrap_seed,
            None,
            None,
        )

    # The shipped before/after block compares a 60-contrast analysis against another 60-contrast
    # analysis and refuses a row it has never seen. The comparison that matters here is over the 60
    # contrasts the two families share: the point estimates must be identical, because adding a
    # policy adds columns and changes no measurement, and the correction must be no looser, because
    # the family is larger.
    # Compared against the registered dated analysis, not the superseded seed x cell one, so the
    # only difference between the two records is how many contrasts the correction covers.
    registered = args.registered or args.results_dir / ("inversion_multiplicity_%s.json" % sc.OUTPUT_DATE)
    payloads["familywise"]["shared_with_registered"] = compare_shared(
        sc._load_json(registered), payloads["familywise"]
    )
    payloads["familywise"]["shared_with_registered"]["registered_file"] = registered.name

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    date = sc.OUTPUT_DATE
    written = {
        "inversion_multiplicity_%s_xvla.json" % date: sc.json.dumps(
            payloads["familywise"], indent=2, sort_keys=True, ensure_ascii=False
        )
        + "\n",
        "inversion_multiplicity_%s_xvla.md" % date: sc.familywise_markdown(payloads["familywise"]),
        "field_contrast_intervals_%s_xvla.json" % date: sc.json.dumps(
            payloads["field_contrasts"], indent=2, sort_keys=True, ensure_ascii=False
        )
        + "\n",
        "field_contrast_intervals_%s_xvla.md" % date: sc.field_contrast_markdown(
            payloads["field_contrasts"]
        ),
    }
    for name, text in written.items():
        (out / name).write_text(text)

    summary = payloads["familywise"]["summary"]
    print(
        "policies=%d contrasts=%d nominal=%d familywise=%d evidence_backed=%d"
        % (
            len(fw.RANKED_POLICIES),
            summary["total_contrasts"],
            summary["nominal_inversions"],
            summary["familywise_surviving_inversions"],
            summary["evidence_backed_familywise_surviving_inversions"],
        ),
        flush=True,
    )
    for name in written:
        print("%s: %s" % (name, out / name), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
