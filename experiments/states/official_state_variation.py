#!/usr/bin/env python3
"""What do the benchmark's own initial states actually vary?

Motivation.  The paper's premise is that a benchmark point score is one point of
a success surface.  That premise is usually argued interpretively.  This script
turns it into a measured property of LIBERO-Object itself: for every task in the
suite it loads the OFFICIAL initial-state bank that ships with the benchmark and
reports, per 7-column object-pose block, how much that object moves across the
official states.

The column the campaign shifts to build off-support states is `rs_idx` (10 in the
frozen selection registry, `/r_val/rs_idx` and `/r_test/rs_idx`); `apply_rs_shift`
in `confirmatory_state_bank.py` translates columns `rs_idx` and `rs_idx + 1`, so
`rs_idx` is the x column of the target object's pose block.  That identification
is registry-derived and is independent of the response-field pilot, which read
the same index from the state layout.

Nothing here is a policy evaluation: it reads shipped arrays and prints
statistics.  No GPU is used and no claim in the paper depends on a model.

Output: a JSON record plus a human-readable Markdown table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# A pose block is 3 position columns followed by 4 quaternion columns.
BLOCK_WIDTH = 7
POS_WIDTH = 3
# Below this, two coordinates are the same number in double precision; the
# observed constant blocks sit at ~1e-17, twelve orders of magnitude under it.
CONSTANT_TOL = 1e-9


def load_official_states(suite_name: str, task_id: int) -> np.ndarray:
    """The official initial-state bank for one task, exactly as shipped."""
    from libero.libero import benchmark  # noqa: PLC0415  (import cost is real)
    from lerobot.envs.libero import get_task_init_states  # noqa: PLC0415

    suite = benchmark.get_benchmark_dict()[suite_name]()
    states = get_task_init_states(suite, task_id)
    try:
        import torch

        if isinstance(states, torch.Tensor):
            states = states.detach().cpu().numpy()
    except ImportError:
        pass
    array = np.asarray(states)
    if array.ndim != 2:
        raise SystemExit(
            "task %d: official init states are %d-dimensional, expected a "
            "(n_states, state_dim) matrix" % (task_id, array.ndim)
        )
    return np.asarray(array, dtype=np.float64)


def block_report(states: np.ndarray, rs_idx: int) -> List[Dict[str, Any]]:
    """Per-object-block position variation across the official states."""
    n_states, state_dim = states.shape
    blocks: List[Dict[str, Any]] = []
    start = rs_idx
    while start + POS_WIDTH <= state_dim:
        pos = states[:, start : start + POS_WIDTH]
        spread = pos.max(axis=0) - pos.min(axis=0)
        blocks.append(
            {
                "start_column": int(start),
                "is_shift_target": bool(start == rs_idx),
                "xyz_range_m": [float(v) for v in spread],
                "xyz_std_m": [float(v) for v in pos.std(axis=0)],
                "constant": bool(spread.max() <= CONSTANT_TOL),
                "varies_in_z": bool(spread[2] > CONSTANT_TOL),
            }
        )
        start += BLOCK_WIDTH
    return blocks


def task_record(suite_name: str, task_id: int, rs_idx: int) -> Dict[str, Any]:
    states = load_official_states(suite_name, task_id)
    blocks = block_report(states, rs_idx)
    varying = [b for b in blocks if not b["constant"]]
    target = blocks[0]
    if not target["is_shift_target"]:
        raise SystemExit("internal error: the first block is not the shift target")
    # The arm occupies the columns before rs_idx.
    arm = states[:, :rs_idx]
    return {
        "task": int(task_id),
        "n_official_states": int(states.shape[0]),
        "state_dim": int(states.shape[1]),
        "states_sha256": hashlib.sha256(states.tobytes()).hexdigest(),
        "rs_idx": int(rs_idx),
        "target_block_constant": bool(target["constant"]),
        "target_xyz_range_m": target["xyz_range_m"],
        "n_pose_blocks": len(blocks),
        "n_varying_blocks": len(varying),
        "max_in_plane_range_m": float(
            max((max(b["xyz_range_m"][0], b["xyz_range_m"][1]) for b in blocks), default=0.0)
        ),
        "any_block_varies_in_z": bool(any(b["varies_in_z"] for b in blocks)),
        "arm_column_max_range": float((arm.max(axis=0) - arm.min(axis=0)).max()),
        "blocks": blocks,
    }


def render_markdown(payload: Dict[str, Any]) -> str:
    rows = payload["tasks"]
    lines = [
        "# What the official LIBERO-Object initial states vary",
        "",
        "Generated %s on %s." % (payload["generated_utc"], payload["host"]),
        "",
        "Each task ships a bank of official initial states. The table reports, across",
        "those states, whether the object the off-support construction displaces",
        "(`rs_idx = %d`) moves at all, how many of the pose blocks move, the largest"
        % payload["rs_idx"],
        "in-plane range over every block, and whether anything moves vertically.",
        "",
        "\"Displaced object\" is exactly the object the campaign translates; it is not a",
        "semantic claim about which object the task names.",
        "",
        "| task | states | pose blocks | blocks that move | displaced object moves | max in-plane range (m) | any vertical variation |",
        "|---:|---:|---:|---:|:--|---:|:--|",
    ]
    for r in rows:
        lines.append(
            "| %d | %d | %d | %d | %s | %.4f | %s |"
            % (
                r["task"],
                r["n_official_states"],
                r["n_pose_blocks"],
                r["n_varying_blocks"],
                "no" if r["target_block_constant"] else "YES",
                r["max_in_plane_range_m"],
                "YES" if r["any_block_varies_in_z"] else "no",
            )
        )
    n = len(rows)
    pinned = sum(1 for r in rows if r["target_block_constant"])
    flat = sum(1 for r in rows if not r["any_block_varies_in_z"])
    max_displaced = max(
        (max(r["target_xyz_range_m"][0], r["target_xyz_range_m"][1]) for r in rows),
        default=0.0,
    )
    lines += [
        "",
        "## Summary",
        "",
        "- Displaced object pinned across every official initial state: **%d of %d tasks**." % (pinned, n),
        "- Largest displacement of that object in any task: **%.4f m**." % max_displaced,
        "- No vertical variation in any pose block: **%d of %d tasks**." % (flat, n),
        "- Largest in-plane range over all tasks and all pose blocks: **%.4f m**."
        % max((r["max_in_plane_range_m"] for r in rows), default=0.0),
        "- Smallest registered off-support cell displacement, for comparison: **%.2f m**."
        % payload["smallest_registered_cell_m"],
        "",
        "Read plainly: the smallest off-support cell displaces the object by %.2f m," % payload["smallest_registered_cell_m"],
        "which is about %.1f times the largest displacement the benchmark's own initial"
        % (payload["smallest_registered_cell_m"] / max_displaced if max_displaced > 0 else float("inf")),
        "states ever apply to it anywhere in the suite, and in %d of %d tasks the benchmark" % (pinned, n),
        "applies none at all. What those states do vary is the arm configuration and the",
        "table-plane placement of some of the other objects, within a few centimetres,",
        "and never the height of anything.",
        "",
        "This is a property of the shipped state banks. It involves no policy and no",
        "model, so it cannot be an artefact of the evaluation harness.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--rs-idx", type=int, default=10,
                    help="target-object x column; the frozen registry uses 10")
    ap.add_argument("--tasks", default="0-9",
                    help="task ids, e.g. '0-9' or '0,5,8'")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument(
        "--smallest-registered-cell", type=float, default=0.04,
        help="smallest registered off-support cell displacement in metres, for the "
             "comparison line; the campaign's reference masks use 0.04 as their "
             "smallest magnitude (results/REFERENCE_MASKS.v1.json)",
    )
    args = ap.parse_args()

    if "-" in args.tasks and "," not in args.tasks:
        lo, hi = args.tasks.split("-", 1)
        task_ids = list(range(int(lo), int(hi) + 1))
    else:
        task_ids = [int(t) for t in args.tasks.split(",") if t.strip()]

    records = []
    for task_id in task_ids:
        rec = task_record(args.suite, task_id, args.rs_idx)
        records.append(rec)
        print(
            "task %d: %d states, target %s, %d/%d blocks move, max in-plane %.4f m, vertical %s"
            % (
                rec["task"],
                rec["n_official_states"],
                "PINNED" if rec["target_block_constant"] else "MOVES",
                rec["n_varying_blocks"],
                rec["n_pose_blocks"],
                rec["max_in_plane_range_m"],
                "YES" if rec["any_block_varies_in_z"] else "no",
            ),
            flush=True,
        )

    payload = {
        "schema": "libero_object_support.official_state_variation.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "suite": args.suite,
        "rs_idx": args.rs_idx,
        "constant_tolerance_m": CONSTANT_TOL,
        "smallest_registered_cell_m": args.smallest_registered_cell,
        "target_index_provenance": (
            "selection_registry.json /r_val/rs_idx and /r_test/rs_idx; "
            "apply_rs_shift translates columns rs_idx and rs_idx+1"
        ),
        "tasks": records,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    args.out_md.write_text(render_markdown(payload))
    print("WROTE %s" % args.out_json, flush=True)
    print("WROTE %s" % args.out_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
