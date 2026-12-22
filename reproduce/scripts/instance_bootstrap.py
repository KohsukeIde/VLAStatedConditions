#!/usr/bin/env python3
"""Shared loader, resampling and number formatting for the LIBERO-Plus per-instance analyses.

Used by build_instruction_horizon.py and build_instruction_intervals.py. Nothing here writes a file.

Input: source_snapshots/eval_table_libero_plus_<suite>.csv, one row per instance and one column per
configuration and instruction condition (bare = original instruction, `_cleanlang` = repaired;
`<policy>_h10` and `<policy>_h10_cleanlang` are the same at an executed horizon of 10), and
source_snapshots/labels_<suite>.csv for the base task of each instance. These are the fix53 refold
of 2026-09-16; they reproduce every (n, original, repaired, gained, lost) row of
source_snapshots/paired_counts_fix53.csv.

Two resampling schemes, both percentile intervals:
  instance  draws the suite's instances with replacement (one multinomial weight vector per draw,
            shared by every column, so each instance's outcomes under every condition move together).
            Estimand: the mean over this fixed instance set.
  task      draws the suite's ten base tasks with replacement and takes every instance of a drawn
            task. Estimand: the mean over a distribution of base tasks like these ten.
Rollout-to-rollout variation of a single instance is not a separate term in either interval.
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
SRC = ROOT / "source_snapshots"
SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
SHOW = {"libero_object": "Object", "libero_spatial": "Spatial", "libero_goal": "Goal",
        "libero_10": "Long"}
BATCH = 500


def base_task(name):
    """LIBERO-Goal labels each base task twice, plain and with a `_moved` suffix; they are one task.
    Same normalisation as scripts/cluster_sensitivity.py."""
    return name[:-6] if name.endswith("_moved") else name


def load_suite(suite, cols):
    """(base-task label per instance, int matrix n x len(cols) with -1 where a record is missing)."""
    with (SRC / ("labels_%s.csv" % suite)).open() as fh:
        task = {int(r["instance"]): base_task(r["task"]) for r in csv.DictReader(fh)}
    with (SRC / ("eval_table_libero_plus_%s.csv" % suite)).open() as fh:
        rows = list(csv.DictReader(fh))
    tasks, X = [], []
    for r in rows:
        tasks.append(task[int(r["instance"])])
        X.append([int(r[c]) if r.get(c, "") in ("0", "1") else -1 for c in cols])
    tasks = np.array(tasks)
    if len(set(tasks)) != 10:
        raise SystemExit("%s has %d base tasks after normalisation, expected 10" % (suite, len(set(tasks))))
    return tasks, np.array(X, dtype=np.int64)


def weighted_means(values, mask, weights):
    """Per-column mean of `values` over observed entries, for each row of `weights` (draws x n)."""
    return (weights @ (values * mask)) / (weights @ mask)


def instance_draws(values, mask, B, seed):
    """B x C matrix of resampled column means, instances drawn with replacement."""
    rng = np.random.default_rng(seed)
    n = values.shape[0]
    p = np.full(n, 1.0 / n)
    out, done = [], 0
    while done < B:
        m = min(BATCH, B - done)
        w = rng.multinomial(n, p, size=m).astype(np.float64)
        out.append(weighted_means(values, mask, w))
        done += m
    return np.vstack(out)


def task_draws(values, mask, tasks, B, seed):
    """B x C matrix of resampled column means, base tasks drawn with replacement."""
    rng = np.random.default_rng(seed)
    ut = sorted(set(tasks))
    S = np.vstack([(values * mask)[tasks == t].sum(axis=0) for t in ut])
    N = np.vstack([mask[tasks == t].sum(axis=0) for t in ut])
    k = rng.multinomial(len(ut), np.full(len(ut), 1.0 / len(ut)), size=B).astype(np.float64)
    return (k @ S) / (k @ N)


def interval(draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def _printed(x):
    return float("%.1f" % x)


def excludes_zero(ci):
    """Judged on the interval as printed (one decimal). An end that prints as 0.0 touches zero: at
    B = 10,000 the percentile end moves by a few tenths of a point from seed to seed, so an end that
    close to zero cannot be called on either side, and the count must agree with the table."""
    return _printed(ci[0]) > 0 or _printed(ci[1]) < 0


def sign_of(ci):
    return 1 if _printed(ci[0]) > 0 else (-1 if _printed(ci[1]) < 0 else 0)


def signed(x):
    """A change or margin in points, text mode: +36.5, $-$12.3, +0.0 for anything that rounds to 0."""
    if abs(x) < 0.05:
        return "+0.0"
    return ("$-$%.1f" % abs(x)) if x < 0 else ("+%.1f" % x)


def bound(x):
    """An interval end, text mode, unsigned when positive. An end within 0.05 of zero prints as 0.0
    whichever side it falls on (see excludes_zero)."""
    if abs(x) < 0.05:
        return "0.0"
    return ("$-$%.1f" % abs(x)) if x < 0 else ("%.1f" % x)


def ci_text(ci):
    return "[%s, %s]" % (bound(ci[0]), bound(ci[1]))


def pct(x):
    return "%.1f" % x
