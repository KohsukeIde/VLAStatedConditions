#!/usr/bin/env python3
"""Episode indices of one LIBERO-Object task's human demonstrations in HuggingFaceVLA/libero.

    python3 human_episodes.py --root <HuggingFaceVLA/libero snapshot> --task T

Prints the indices comma-separated (the form lerobot-train's --dataset.episodes takes). A task is
identified by its exact instruction; the instruction of task T is LIBERO-Object's task T in the
benchmark's own order (libero.libero.benchmark, task orders [0..9]).
"""
import argparse
import glob
import os

import pandas as pd

OBJECT_TASKS = [
    "pick up the alphabet soup and place it in the basket",
    "pick up the cream cheese and place it in the basket",
    "pick up the salad dressing and place it in the basket",
    "pick up the bbq sauce and place it in the basket",
    "pick up the ketchup and place it in the basket",
    "pick up the tomato sauce and place it in the basket",
    "pick up the butter and place it in the basket",
    "pick up the milk and place it in the basket",
    "pick up the chocolate pudding and place it in the basket",
    "pick up the orange juice and place it in the basket",
]


def episodes(root, task):
    files = sorted(glob.glob(os.path.join(root, "meta", "episodes", "**", "*.parquet"), recursive=True))
    if not files:
        raise SystemExit("no episode metadata under %s/meta/episodes" % root)
    meta = pd.concat([pd.read_parquet(f, columns=["episode_index", "tasks"]) for f in files])
    want = OBJECT_TASKS[task]
    hits = sorted(int(r.episode_index) for r in meta.itertuples() if list(r.tasks) == [want])
    if not hits:
        raise SystemExit("no episode of task %d (%r)" % (task, want))
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", type=int, required=True, choices=range(10))
    args = ap.parse_args()
    print(",".join(map(str, episodes(args.root, args.task))))


if __name__ == "__main__":
    main()
