#!/usr/bin/env python3
"""Adaptation follow-up: fine-tuning on the benchmark's own human demonstrations.

pi0.5 and SmolVLA are fine-tuned on each LIBERO-Object task's human demonstrations (HuggingFaceVLA/libero,
the task's episodes; recipe of the adaptation study; training seeds 1-3; tasks 0-9), and SmolVLA also on
the scripted demonstrations of tasks 0, 5 and 8. Each fine-tuned model and its base model are evaluated on
the same pinned initial states: the standard condition under evaluation seeds 0-9, the translated
conditions under seeds 0-2, at h=5 and at h=10.

For each task, the change in the standard score and in reference-selected success (the conditions
VLA-JEPA keeps at 75% at its default horizon, as in the paper) is the fine-tuned mean over training seeds
minus the base model. Intervals: 2,000 draws that resample the 20 initial states of each task (paired
between base and fine-tuned models) and the three training seeds; the ten-task mean weights tasks equally.

Records: data/pinned/RB_{human_pi05,human_smolvla,smolvla_scripted,base_pi05_h5,base_smolvla_h5,
base_h10_std}.jsonl.gz, and C2, C3, C4, BREADTH_h10 for the base models' existing evaluations.
Writes data/adaptation_extra.json and prints a summary.
"""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
PIN = ROOT / "data" / "pinned"
STATES, TAU, DRAWS, SEED = 20, 0.75, 2000, 20261108
STANDARD = ("0", "0")


def records(files, keep):
    for f in files:
        if not (PIN / f).exists():
            continue
        with gzip.open(PIN / f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if keep(r):
                    yield r


def table(rs):
    """succ[(label, task, cell)] -> successes per state summed over seeds, n[...] -> seeds."""
    succ = defaultdict(lambda: np.zeros(STATES))
    seeds = defaultdict(set)
    for r in rs:
        key = (r["policy"], int(r["task"]), (str(r["dx"]), str(r["dy"])))
        succ[key][int(r["bank_state"])] += bool(r["success"])
        seeds[key].add(int(r["seed"]))
    return dict(succ), {k: len(v) for k, v in seeds.items()}


def kept_conditions():
    c2, n = table(records(["C2_pinned_episodes.jsonl.gz"], lambda r: r["part"] == "state_default"))
    out = {}
    for t in range(10):
        cells = [c for (m, tt, c) in c2 if m in ("vjepa", "vlajepa_official_ckpt") and tt == t and c != STANDARD]
        out[t] = [c for c in cells
                  if sum(c2[(m, t, c)].sum() for m in ("vjepa", "vlajepa_official_ckpt") if (m, t, c) in c2)
                  / (STATES * sum(n[(m, t, c)] for m in ("vjepa", "vlajepa_official_ckpt") if (m, t, c) in n)) >= TAU]
    return out


def score(succ, n, label, task, cells, idx=None):
    """Mean success over cells for one model and task; idx resamples states (draws x 20)."""
    vals = []
    for c in cells:
        k = (label, task, c)
        if k not in succ:
            raise SystemExit("missing evaluation %s" % (k,))
        a = succ[k]
        vals.append(a.sum() / (STATES * n[k]) if idx is None else a[idx].sum(axis=1) / (STATES * n[k]))
    return np.mean(vals, axis=0)


def analyse(base, ft_paths, kept, h, rng):
    """base: (succ, n, label); ft_paths: {task: [label per training seed]}."""
    bs, bn, bl = base
    rows = {}
    task_std_draws, task_sel_draws = [], []
    for t, labels in sorted(ft_paths.items()):
        if not kept[t]:
            continue
        idx = rng.integers(0, STATES, size=(DRAWS, STATES))
        pick = rng.integers(0, len(labels), size=(DRAWS, len(labels)))
        fs, fn = ft_data[h]
        b_std, b_sel = score(bs, bn, bl, t, [STANDARD]), score(bs, bn, bl, t, kept[t])
        f_std = np.array([score(fs, fn, l, t, [STANDARD]) for l in labels])
        f_sel = np.array([score(fs, fn, l, t, kept[t]) for l in labels])
        bd_std, bd_sel = score(bs, bn, bl, t, [STANDARD], idx), score(bs, bn, bl, t, kept[t], idx)
        fd_std = np.array([score(fs, fn, l, t, [STANDARD], idx) for l in labels])  # seeds x draws
        fd_sel = np.array([score(fs, fn, l, t, kept[t], idx) for l in labels])
        cols = np.arange(DRAWS)
        d_std = fd_std[pick, cols[:, None]].mean(axis=1) - bd_std
        d_sel = fd_sel[pick, cols[:, None]].mean(axis=1) - bd_sel
        task_std_draws.append(d_std)
        task_sel_draws.append(d_sel)
        rows[t] = dict(base_standard=float(b_std), base_selected=float(b_sel),
                       ft_standard=[float(x) for x in f_std], ft_selected=[float(x) for x in f_sel],
                       change_standard=float(f_std.mean() - b_std), change_selected=float(f_sel.mean() - b_sel),
                       ci_standard=[float(np.percentile(d_std, 2.5)), float(np.percentile(d_std, 97.5))],
                       ci_selected=[float(np.percentile(d_sel, 2.5)), float(np.percentile(d_sel, 97.5))])
    ms, ml = np.mean(task_std_draws, axis=0), np.mean(task_sel_draws, axis=0)
    summary = dict(tasks=len(rows),
                   mean_change_standard=float(np.mean([r["change_standard"] for r in rows.values()])),
                   mean_change_selected=float(np.mean([r["change_selected"] for r in rows.values()])),
                   ci_mean_standard=[float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))],
                   ci_mean_selected=[float(np.percentile(ml, 2.5)), float(np.percentile(ml, 97.5))],
                   tasks_selected_below_zero=sum(r["ci_selected"][1] < 0 for r in rows.values()),
                   tasks_standard_within_5=sum(abs(r["change_standard"]) <= 0.05 for r in rows.values()))
    return dict(summary=summary, tasks=rows)


def main():
    global ft_data
    rng = np.random.default_rng(SEED)
    kept = kept_conditions()
    rb = ["RB_human_pi05.jsonl.gz", "RB_human_smolvla.jsonl.gz", "RB_smolvla_scripted.jsonl.gz"]
    ft_data = {h: table(records(rb, lambda r, h=h: r.get("nact") == h)) for h in (5, 10)}

    # Base models at each horizon: existing evaluations plus the added standard seeds and tasks.
    def base(label_set, h, extra_parts):
        rs = list(records(["C2_pinned_episodes.jsonl.gz", "C3_pinned_episodes.jsonl.gz", "C4_pinned_episodes.jsonl.gz",
                           "BREADTH_h10_pinned_episodes.jsonl.gz", "RB_base_pi05_h5.jsonl.gz",
                           "RB_base_smolvla_h5.jsonl.gz", "RB_base_h10_std.jsonl.gz"],
                          lambda r: r["policy"] in label_set and r["part"] in extra_parts))
        for r in rs:
            r["policy"] = "BASE"
        s, n = table(rs)
        return s, n, "BASE"

    pi05_base = {5: base({"pi05_libero_ckpt"}, 5, {"adaptation_core", "base_pi05_h5"}),
                 10: base({"pi05_libero_ckpt"}, 10, {"state_h10", "base_h10_std"})}
    smol_base = {5: base({"smolvla_official_ckpt"}, 5, {"base_smolvla_h5"}),
                 10: base({"smolvla_official_ckpt"}, 10, {"state_h10", "base_h10_std"})}
    path = "outputs/train/%s_vla_%s_task%d_ts%d/checkpoints/last/pretrained_model"
    out = {}
    for name, model, regime, tasks, bases in (
            ("pi05_human", "pi05", "human", range(10), pi05_base),
            ("smolvla_human", "smolvla", "human", range(10), smol_base),
            ("smolvla_scripted", "smolvla", "curated_n200", (0, 5, 8), smol_base)):
        for h in (5, 10):
            ft = {t: [path % (model, regime, t, s) for s in (1, 2, 3)] for t in tasks}
            try:
                out["%s_h%d" % (name, h)] = analyse(bases[h], ft, kept, h, rng)
            except SystemExit as e:
                out["%s_h%d" % (name, h)] = "incomplete: %s" % e
    (ROOT / "data" / "adaptation_extra.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, v if isinstance(v, str) else json.dumps(v["summary"]))


if __name__ == "__main__":
    main()
