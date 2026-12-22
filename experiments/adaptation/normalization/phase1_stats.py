#!/usr/bin/env python3
"""Phase-1 statistics: multiplicity-corrected inversion
tests and R3 direct contrasts with the training seed as the top-level cluster.

Part A: matched-horizon inversion (T6) with Holm correction.
  Per task: diff = field(pi0.5@7) − field(VLA-JEPA@7), hierarchical bootstrap
  (eval seed -> episodes; cells fixed), two-sided bootstrap p via CI inversion,
  then Holm across the six-task family. No same-init pairing assumed.

Part B: R3 direct contrasts with training seed as the TOP cluster.
  Δcurated  = field(curated) − field(base)
  Δbroad    = field(broad)   − field(base)
  Δinteract = (field−bench)_curated − (field−bench)_base
  Bootstrap: training seeds (n=3, with replacement) -> eval seeds -> episodes.
  Reported per (task, horizon) with percentile 95% CIs.

Fixed RNG; regenerates byte-identically.

Protocol conformance is MANDATORY and has no skip
flag; nothing is written before it passes. Manifests are read from
`results/manifests/<tag>.json` through `protocol_conformance.require_conformance`:

  Part A  per task, the VLA-JEPA campaign `xsuite_<task>` and the pi0.5
          campaign `xh_<task>_h7` must agree on suite, task, shift index,
          cells, evaluation seeds and episodes per cell. `n_action_steps` is
          the DECLARED designed-equal field: the xh_h7 manifest attests 7 and
          the xsuite manifest attests only `checkpoint_default` (VLA-JEPA's
          shipped chunk, 7 by construction of the matched-horizon design); the
          two are checked to be exactly those values and the equality is
          printed as designed, not attested.
  Part B  every (task, horizon) block is one campaign (`r3rep_t{t}_h{h}`),
          checked on every field; per task the four horizons are additionally
          checked with `n_action_steps` as the designed difference, since the
          table lines them up.
"""

from __future__ import annotations

import argparse
import collections
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1] / "analysis"))

from bootstrap_utils import draw_evaluation_plan  # noqa: E402

OFF = (("0.04", "0"), ("0.08", "0"), ("0.12", "0"), ("-0.08", "0"), ("0", "-0.08"))
BENCH = ("0", "0")
T6_TASKS = ("libero_10_t2", "libero_10_t5", "libero_10_t9",
            "libero_goal_t6", "libero_goal_t8", "libero_goal_t9")
R3_TASKS = (0, 5, 8)
R3_HORIZONS = (5, 10, 20, 50)
MANIFEST_ROOT = Path("results/manifests")
MATCHED_HORIZON = 7
CHECKPOINT_DEFAULT = "checkpoint_default"
# Every legacy-attestable evaluation-protocol field except n_action_steps.
HORIZON_DESIGNED_FIELDS = ("suite", "task_id", "rs_idx", "cells", "evaluation_seeds", "episodes_per_cell")
# The design block every Phase-1 row comes from (evaluation seeds 0-2 on the
# six registered cells); a manifest that also records a later seed top-up is
# compared on this block only.
PHASE1_DESIGN_BLOCK = "canonical"


def _summary(report: dict) -> dict:
    keys = ("campaigns", "conformant", "canonicality", "conformance_level", "compared_fields",
            "unverified_fields", "design_block", "design_blocks", "design_block_differences", "protocol_hashes")
    return {key: report.get(key) for key in keys}


def check_conformance(results_root: Path, t6_tasks=T6_TASKS, r3_tasks=R3_TASKS, r3_horizons=R3_HORIZONS) -> dict:
    """MANDATORY: raise `ConformanceError` unless every campaign a Phase-1
    contrast touches was measured alike (see the module docstring for the two
    declared n_action_steps rules). No skip flag."""
    from protocol_conformance import (  # noqa: WPS433
        REPORT_SCHEMA, ConformanceError, load_manifest, normalize_manifest, require_conformance,
    )
    results_root = Path(results_root)
    groups = collections.OrderedDict()
    horizon_attestation = collections.OrderedDict()
    problems = []
    for t in t6_tasks:
        vj, p7 = f"xsuite_{t}", f"xh_{t}_h7"
        groups[f"A/{t}"] = _summary(require_conformance(
            results_root, [vj, p7], fields=HORIZON_DESIGNED_FIELDS, design_block=PHASE1_DESIGN_BLOCK))
        declared = {tag: normalize_manifest(load_manifest(results_root, tag))["evaluation_protocol"].get("n_action_steps")
                    for tag in (vj, p7)}
        horizon_attestation[f"A/{t}"] = {
            "xh_h7": declared[p7], "xsuite": declared[vj],
            "status": ("designed-equal: xh attests 7, xsuite attests checkpoint_default (VLA-JEPA shipped chunk = 7 "
                       "by construction of the matched-horizon design; NOT attested by the xsuite manifest)"
                       if declared[vj] == CHECKPOINT_DEFAULT else "attested equal"),
        }
        if declared[p7] != MATCHED_HORIZON:
            problems.append({"path": "evaluation_protocol.n_action_steps", "kind": "value",
                             "values": {p7: declared[p7], "expected": MATCHED_HORIZON}})
        if declared[vj] not in (MATCHED_HORIZON, CHECKPOINT_DEFAULT):
            problems.append({"path": "evaluation_protocol.n_action_steps", "kind": "value",
                             "values": {vj: declared[vj], "expected": [MATCHED_HORIZON, CHECKPOINT_DEFAULT]}})
    for task in r3_tasks:
        tags = [f"r3rep_t{task}_h{h}" for h in r3_horizons]
        for tag in tags:
            groups[f"B/{tag}"] = _summary(require_conformance(results_root, [tag], design_block=PHASE1_DESIGN_BLOCK))
        groups[f"B/t{task}/horizons"] = _summary(require_conformance(
            results_root, tags, fields=HORIZON_DESIGNED_FIELDS, design_block=PHASE1_DESIGN_BLOCK))
        for h, tag in zip(r3_horizons, tags):
            declared = normalize_manifest(load_manifest(results_root, tag))["evaluation_protocol"].get("n_action_steps")
            horizon_attestation[f"B/{tag}"] = {"tag_horizon": h, "manifest_n_action_steps": declared}
            if declared != h:
                problems.append({"path": "evaluation_protocol.n_action_steps", "kind": "horizon_tag_mismatch",
                                 "values": {tag: declared, tag + " (tag)": h}})
    if problems:
        raise ConformanceError(
            "phase1_stats: n_action_steps is not what the design declares: "
            + "; ".join(f"{p['kind']}: {p['values']}" for p in problems),
            {"schema": REPORT_SCHEMA, "conformant": False, "campaigns": sorted(horizon_attestation),
             "mismatches": problems, "unverified_fields": []})
    return {
        "root": str(results_root), "mandatory": True, "skip_flag": None,
        "design_block": PHASE1_DESIGN_BLOCK,
        "designed_differences": (
            "Part A: n_action_steps designed-equal (xh_h7 = 7 attested; xsuite = checkpoint_default, VLA-JEPA's "
            "shipped chunk, 7 by construction, not attested); Part B: n_action_steps differs across horizons by design; "
            f"every group is projected onto the '{PHASE1_DESIGN_BLOCK}' design block (seeds 0-2 x six cells), and "
            "blocks some campaigns carry beyond it are listed per group"),
        "groups": dict(groups),
        "horizon_attestation": dict(horizon_attestation),
        "summary": f"{len(groups)} groups conformant on design block '{PHASE1_DESIGN_BLOCK}'",
    }


def conformance_lines(conformance: dict) -> list:
    lines = ["## Protocol conformance (mandatory, no skip flag)", "",
             f"Root `{conformance['root']}`; {conformance['summary']}.",
             f"Designed differences: {conformance['designed_differences']}.",
             "", "| group | campaigns | level | design block | compared fields | unverified by every manifest | block differences (declared) |",
             "|---|---|---|---|---|---|---|"]
    for name, group in conformance["groups"].items():
        diffs = group.get("design_block_differences") or []
        diff_text = "; ".join(f"{d['block_id']}: absent in {', '.join(d['absent_in'])}" for d in diffs) or "none"
        lines.append(f"| {name} | {', '.join(group['campaigns'])} | {group['conformance_level']} | "
                     f"{group.get('design_block')} | {', '.join(group['compared_fields'])} | "
                     f"{', '.join(group['unverified_fields']) or '--'} | {diff_text} |")
    lines += ["", "n_action_steps attestation per group:", ""]
    for name, entry in conformance["horizon_attestation"].items():
        lines.append(f"- {name}: " + ", ".join(f"{k}={v}" for k, v in entry.items()))
    return lines


class EpisodeOrderError(ValueError):
    """An episode block cannot be placed on the initial-state axis by id."""


def load_blocks(csv_path: Path, seeds=None):
    """Read an episode CSV into {(campaign, policy): {seed: {cell: successes}}}
    with every block's successes ORDERED BY EPISODE ID, not by row position.

    Position i of every array is initial state i of the task's fixed pool,
    which is what the paired, state-clustered bootstrap (`stat_mean` with a
    shared plan) relies on to line up policies, seeds and cells. An earlier
    version of this loader appended successes in CSV read order and never
    read the `episode` column, so a permuted row order would silently change
    every paired interval (no shipped file was permuted, measured over all
    fourteen harvested CSVs, but nothing enforced it).  The loader now
    refuses, naming the block:

      * a CSV without an `episode` column;
      * a duplicated episode id inside a block;
      * a block whose ids are not exactly 0..N-1 (a gap, or an offset start).

    `seeds`, if given, keeps only rows whose evaluation seed is in that set
    (the O3 confirmation reads seeds 3-5 out of a mixed harvest)."""
    csv_path = Path(csv_path)
    out = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        if "episode" not in (reader.fieldnames or []):
            raise EpisodeOrderError(
                f"{csv_path}: no `episode` column; a block cannot be ordered by initial state without it")
        for row in reader:
            seed = int(row["seed"])
            if seeds is not None and seed not in seeds:
                continue
            block = out[(row["campaign"], row["policy"])][seed][(row["dx"], row["dy"])]
            try:
                episode = int(row["episode"])
            except (TypeError, ValueError):
                raise EpisodeOrderError(
                    f"{csv_path}: non-integer episode id {row['episode']!r} in block "
                    f"campaign={row['campaign']} policy={row['policy']} seed={seed} cell=({row['dx']},{row['dy']})")
            if episode in block:
                raise EpisodeOrderError(
                    f"{csv_path}: duplicate episode id {episode} in block campaign={row['campaign']} "
                    f"policy={row['policy']} seed={seed} cell=({row['dx']},{row['dy']})")
            block[episode] = int(row["success"])
    result = {}
    for key, per_seed in out.items():
        result[key] = {}
        for seed, cells in per_seed.items():
            result[key][seed] = {}
            for cell, by_episode in cells.items():
                ids = sorted(by_episode)
                if ids != list(range(len(ids))):
                    raise EpisodeOrderError(
                        f"{csv_path}: episode ids in block campaign={key[0]} policy={key[1]} seed={seed} "
                        f"cell={cell} are {ids[:6]}{'..' if len(ids) > 6 else ''} ({len(ids)} rows), not the "
                        f"contiguous range 0..{max(ids)}; a gap or offset would misalign initial states across policies")
                result[key][seed][cell] = np.asarray([by_episode[i] for i in ids])
    return result


def load(csv_path: Path):
    """All seeds; see `load_blocks`."""
    return load_blocks(csv_path)


def draw_plan(rng, n_seeds=3, n_eps=20, cells=OFF + (BENCH,)):
    """One resampling plan per bootstrap replicate, shared by every quantity in
    that replicate: seed slots and ONE initial-state index
    vector are drawn once, so field/bench and arm/arm contrasts keep the
    covariance they share through common eval seeds and common init states.

    Delegates to `bootstrap_utils.draw_evaluation_plan`.  This
    used to be a second, independent implementation, and it carried the same
    issue as the shared primitive: it drew a
    SEPARATE episode index vector per (cell, slot), which treats the repeated
    measurements of one initial state as fresh states and makes every interval
    too narrow.  There is now exactly one draw in the repository, so the two
    paths cannot drift apart again."""
    return draw_evaluation_plan(rng, n_seeds, n_eps, cells)


def stat_mean(block, cells, plan=None):
    """Cell-balanced mean over `cells`; None if any (cell) empty across seeds."""
    seeds = sorted(block)
    if not seeds:
        return None
    if plan is not None:
        slots = [(seeds[i % len(seeds)], k)
                 for k, i in enumerate(plan["seed_idx"])]
    else:
        slots = [(s, None) for s in seeds]
    per = []
    for c in cells:
        vals = []
        for s, k in slots:
            eps = block.get(s, {}).get(c)
            if eps is None or len(eps) == 0:
                return None
            if plan is not None:
                eps = eps[plan["ep_idx"][(c, k)] % len(eps)]
            vals.append(eps.mean())
        per.append(float(np.mean(vals)))
    return float(np.mean(per))


def boot_p(diffs: np.ndarray, point: float) -> float:
    """Two-sided bootstrap p by sign inversion of the replicate distribution."""
    if point >= 0:
        p = 2 * np.mean(diffs <= 0)
    else:
        p = 2 * np.mean(diffs >= 0)
    return float(min(1.0, max(p, 1.0 / (len(diffs) + 1))))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes-csv", type=Path, required=True)
    ap.add_argument("--replicates", type=int, default=10000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--results-root", type=Path, default=MANIFEST_ROOT,
                    help="manifest root (results/manifests/<tag>.json); conformance is mandatory, no skip flag")
    a = ap.parse_args(argv)
    conformance = check_conformance(a.results_root)
    print(f"protocol conformance: {conformance['summary']}")
    data = load(a.episodes_csv)
    rng = np.random.default_rng(20260821)
    L = ["<!-- GENERATED by scripts/phase1_stats.py -->",
         "# Phase-1 statistics: Holm-corrected inversion + R3 contrasts\n",
         f"Protocol conformance (mandatory, no skip flag): {conformance['summary']}; the compared fields per",
         "group and the n_action_steps attestation are listed at the end of this file.\n"]

    # Part A
    L += ["## A. Matched-horizon inversion, Holm-corrected over the 6-task family\n",
          "| task | diff (pi0.5@7 − VJ@7) | 95% CI | p_boot | p_Holm |",
          "|---|---:|---|---:|---:|"]
    raw_p, rows = {}, {}
    for t in T6_TASKS:
        vj = data.get((f"xsuite_{t}", "vlajepa_official_ckpt")) or data.get((f"xsuite_{t}", "vjepa"))
        p7 = data.get((f"xh_{t}_h7", "pi05_libero_ckpt"))
        if not vj or not p7:
            rows[t] = None
            continue
        pt_v, pt_p = stat_mean(vj, OFF), stat_mean(p7, OFF)
        if None in (pt_v, pt_p):
            rows[t] = None
            continue
        point = pt_p - pt_v
        boots = []
        for _ in range(a.replicates):
            plan = draw_plan(rng)
            bv, bp = stat_mean(vj, OFF, plan), stat_mean(p7, OFF, plan)
            if None not in (bv, bp):
                boots.append(bp - bv)
        boots = np.asarray(boots)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        raw_p[t] = boot_p(boots, point)
        rows[t] = (point, lo, hi)
    adj = holm(raw_p)
    n_sig = 0
    for t in T6_TASKS:
        if rows.get(t) is None:
            L.append(f"| {t} | -- | (missing) | -- | -- |")
            continue
        point, lo, hi = rows[t]
        sig = adj[t] < 0.05
        n_sig += sig and point > 0
        L.append(f"| {t} | {point:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {raw_p[t]:.4f} | "
                 f"{adj[t]:.4f}{' *' if sig else ''} |")
    L.append(f"\nHolm-significant positive inversions: **{n_sig}/6** "
             "(benchmark point favors VLA-JEPA on 6/6 throughout).\n")

    # Part B
    L += ["## B. R3 direct contrasts (training seed = TOP bootstrap cluster)\n",
          "| task | h | Δcurated [95% CI] | Δbroad [95% CI] | Δinteraction [95% CI] |",
          "|---:|---:|---|---|---|"]

    def r3_block(task, h, arm, ts):
        pol = ("pi05_libero_ckpt" if arm == "base" else
               f"outputs_train_pi05_vla_{arm}_n200_task{task}_ts{ts}_checkpoints_last_pretrained_model")
        return data.get((f"r3rep_t{task}_h{h}", pol))

    def arm_stat(task, h, arm, cells, plan=None, ts_choice=None):
        if arm == "base":
            return stat_mean(r3_block(task, h, "base", None) or {}, cells, plan)
        tss = ts_choice if ts_choice is not None else (1, 2, 3)
        vals = []
        for ts in tss:
            b = r3_block(task, h, arm, ts)
            v = stat_mean(b or {}, cells, plan)
            if v is None:
                return None
            vals.append(v)
        return float(np.mean(vals))

    for task in R3_TASKS:
        for h in R3_HORIZONS:
            def contrasts(rng=None):
                ts, plan = None, None
                if rng is not None:
                    ts = tuple(int(x) for x in rng.integers(1, 4, 3))
                    plan = draw_plan(rng)
                fb = arm_stat(task, h, "base", OFF, plan)
                bb = arm_stat(task, h, "base", (BENCH,), plan)
                fc = arm_stat(task, h, "curated", OFF, plan, ts)
                bc = arm_stat(task, h, "curated", (BENCH,), plan, ts)
                fr = arm_stat(task, h, "broad", OFF, plan, ts)
                if None in (fb, bb, fc, bc, fr):
                    return None
                return (fc - fb, fr - fb, (fc - bc) - (fb - bb))
            pt = contrasts()
            if pt is None:
                L.append(f"| {task} | {h} | (episode data incomplete) | | |")
                continue
            reps = [contrasts(rng) for _ in range(a.replicates // 4)]
            reps = np.asarray([r for r in reps if r is not None])
            cells_out = []
            for i in range(3):
                lo, hi = np.percentile(reps[:, i], [2.5, 97.5])
                cells_out.append(f"{pt[i]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            L.append(f"| {task} | {h} | " + " | ".join(cells_out) + " |")
    L.append("\nΔinteraction < 0 means curated fine-tuning worsened the field-vs-bench "
             "gap relative to base, the benchmark-blindness direction.\n")
    L += conformance_lines(conformance)
    a.out.write_text("\n".join(L) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
