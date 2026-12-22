#!/usr/bin/env python3
"""Aggregate the SimplerEnv horizon sweep into per-task success rates.

Each cell is one (policy, benchmark, chunk_size) run of run_horizon_sweep.sh, written to
$OUTPUT_ROOT/results/<policy>_<bench>_c<chunk>/ as the harness's own per-task
"SimplerEnvBenchmark_*_aggregate.json" files (Ai2 vla-evaluation-harness v0.5.0). Each such file
has a top-level "tasks" list; this script reads every cell directory under the results root and
writes one JSON record per (policy, bench, chunk, task) with the fields policy, bench, chunk,
task, n, successes, success and job (the cell directory name, or an id from --job-id-map). Every
cell in this sweep is 24 episodes per task.

  python3 aggregate_horizon.py --output-root "$OUTPUT_ROOT" -o horizon.json --summary

--output-root DIR reads DIR/results (the layout run_horizon_sweep.sh writes; default: the
OUTPUT_ROOT environment variable); --results-root names the results directory itself. --summary
also prints, per (policy, bench, chunk), the mean over tasks of the per-task success fraction in
percent, the value the paper's SimplerEnv table shows.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys
from pathlib import Path

# Directory-name prefixes this sweep uses, longest first so "xvla_wx" is not
# swallowed by a shorter false match.
KNOWN_POLICIES = ("xvla_wx", "xvla_gr", "dbcogact")
KNOWN_BENCHES = ("gr_vm", "wx")
EPISODES_PER_TASK = 24


def parse_cell_dir_name(name: str) -> tuple[str, str, int]:
    m = re.match(r"^(%s)_(%s)_c(\d+)$" % ("|".join(KNOWN_POLICIES), "|".join(KNOWN_BENCHES)), name)
    if not m:
        raise ValueError(f"cell directory name {name!r} does not match <policy>_<bench>_c<chunk>")
    policy, bench, chunk = m.group(1), m.group(2), int(m.group(3))
    return policy, bench, chunk


def load_task_records(cell_dir: Path) -> list[dict]:
    """Read every harness aggregate JSON in a cell directory; return per-task rows."""
    rows = []
    for p in sorted(glob.glob(str(cell_dir / "*.json"))):
        try:
            payload = json.loads(Path(p).read_text())
        except (OSError, json.JSONDecodeError):
            continue
        tasks = payload.get("tasks")
        if not tasks:
            continue
        for t in tasks:
            name = t.get("task") or payload.get("benchmark")
            episodes = t.get("episodes") or []
            n = t.get("num_episodes") or len(episodes)
            mean_success = t.get("mean_success")
            if episodes:
                successes = sum(
                    1 for e in episodes
                    if e.get("success") is True or e.get("metrics", {}).get("success") in (True, 1, 1.0)
                )
            elif mean_success is not None and n:
                successes = round(mean_success * n)
            else:
                continue
            if name is None or not n:
                continue
            rows.append({"task": name, "n": int(n), "successes": int(successes)})
    return rows


def pct3(x: float) -> str:
    """The paper's rounding: the fraction to three places, then percent to one decimal."""
    return "%.1f" % (100 * float("%.3f" % x))


def summary(records: list[dict]) -> list[str]:
    per = collections.defaultdict(list)
    for r in records:
        per[(r["policy"], r["bench"], r["chunk"])].append(r["success"])
    return ["%-9s %-6s h=%-3d %s%% over %d task(s)" % (p, b, c, pct3(sum(v) / len(v)), len(v))
            for (p, b, c), v in sorted(per.items())]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-root", type=Path, default=None,
                    help="OUTPUT_ROOT of run_horizon_sweep.sh; reads its results/ subdirectory")
    ap.add_argument("--results-root", type=Path, default=None,
                    help="directory holding one subdirectory per (policy, bench, chunk) cell")
    ap.add_argument("--job-id-map", type=Path, default=None,
                    help="optional JSON {cell_dir_name: job_id}; default is the directory name")
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="write the JSON record list here (default: print to stdout)")
    ap.add_argument("--summary", action="store_true",
                    help="also print the per-configuration mean over tasks, in percent, to stderr")
    args = ap.parse_args()

    if args.results_root is not None and args.output_root is not None:
        ap.error("pass --output-root or --results-root, not both")
    results_root = args.results_root
    if results_root is None:
        output_root = args.output_root or (Path(os.environ["OUTPUT_ROOT"]) if os.environ.get("OUTPUT_ROOT") else None)
        if output_root is None:
            ap.error("pass --output-root (or set OUTPUT_ROOT) or --results-root")
        results_root = output_root / "results"
    if not results_root.is_dir():
        ap.error(f"{results_root} is not a directory")

    job_id_map: dict[str, str] = {}
    if args.job_id_map is not None:
        job_id_map = json.loads(args.job_id_map.read_text())

    records = []
    for cell_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        try:
            policy, bench, chunk = parse_cell_dir_name(cell_dir.name)
        except ValueError as exc:
            print(f"skipping {cell_dir.name}: {exc}", file=sys.stderr)
            continue
        job = job_id_map.get(cell_dir.name, cell_dir.name)
        task_rows = load_task_records(cell_dir)
        if not task_rows:
            print(f"warning: no per-task aggregate JSON found in {cell_dir}", file=sys.stderr)
        for row in task_rows:
            if row["n"] != EPISODES_PER_TASK:
                print(f"warning: {cell_dir.name}/{row['task']} has n={row['n']}, "
                      f"expected {EPISODES_PER_TASK}", file=sys.stderr)
            records.append({
                "policy": policy,
                "bench": bench,
                "chunk": chunk,
                "task": row["task"],
                "n": row["n"],
                "successes": row["successes"],
                "success": round(row["successes"] / row["n"], 4) if row["n"] else None,
                "job": job,
            })

    text = json.dumps(records, indent=1) + "\n"
    if args.output is not None:
        args.output.write_text(text)
    else:
        print(text, end="")
    if args.summary:
        for line in summary(records):
            print(line, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
