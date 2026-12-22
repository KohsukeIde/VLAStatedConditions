#!/usr/bin/env python3
"""Follow-up analyses of the initial-state and adaptation studies.

1. Fresh reference rollouts. VLA-JEPA rerun on all 50 translated conditions with
   start seeds 100/200/300 (data/pinned/RB_refseed.jsonl.gz): which conditions it keeps at 75%,
   compared with the conditions kept by its original rollouts (seeds 0-2, C2), and the margins
   between the five compared models at h=10 under the fresh selection, with intervals that include
   the selection (as scripts/build_reference_margins.py).
2. Held-out placements. Five translations per task never used to select
   or report anything (RB_heldout_ref for VLA-JEPA at its default horizon, RB_heldout_h10 for the
   compared models at h=10). The held-out reference-selected success is computed on the held-out
   conditions VLA-JEPA keeps. For each pair of models: the order given by the standard score, by
   the reference-selected score on the original conditions, and on the held-out conditions.
3. Checkpoint choice (adaptation). For each of tasks 0, 5, 8, the candidates are the base pi0.5 and
   21 fine-tuned checkpoints (seven regimes x three training seeds, random subset 11), all at h=5.
   One rule picks the candidate with the highest standard score, the other the candidate with the
   highest reference-selected success on the original conditions; both are scored on the held-out
   conditions (RB_heldout_adapt). Kendall's tau between each score and the held-out score across the
   22 candidates.

Writes data/states_extra.json and prints a summary. Every number comes from episode records.
"""
from collections import defaultdict
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
PIN = ROOT / "data" / "pinned"
STATES, TAU, DRAWS, SEED = 20, 0.75, 10000, 20261106  # the draws of build_reference_margins.py, so shared intervals match
STANDARD = ("0", "0")
NAME = {"pi0_official_ckpt": "pi0", "pi05_libero_ckpt": "pi0.5", "pi05": "pi0.5", "smolvla_official_ckpt": "SmolVLA",
        "smolvlap_official_ckpt": "SmolVLA-LP", "ckpts/xvla": "X-VLA", "vjepa": "VLA-JEPA",
        "vlajepa_official_ckpt": "VLA-JEPA"}
MODELS = ["pi0", "pi0.5", "SmolVLA", "SmolVLA-LP", "X-VLA"]


def load(files, parts=None):
    """succ[(model, task, (dx, dy))] -> successes per initial state (summed over seeds); n[...] -> seeds."""
    succ = defaultdict(lambda: np.zeros(STATES))
    seeds = defaultdict(set)
    for f in files:
        with gzip.open(PIN / f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if parts is not None and r["part"] not in parts:
                    continue
                m = NAME.get(r["policy"], r["policy"])
                key = (m, int(r["task"]), (str(r["dx"]), str(r["dy"])))
                succ[key][int(r["bank_state"])] += bool(r["success"])
                seeds[key].add(int(r["seed"]))
    return dict(succ), {k: len(v) for k, v in seeds.items()}


def rate(succ, nseed, key, idx=None):
    a = succ[key]
    return a.sum() / (STATES * nseed[key]) if idx is None else a[idx].sum(axis=-1) / (STATES * nseed[key])


def kept(ref, rn, model, task, cells, idx=None):
    return [(c, rate(ref, rn, (model, task, c), idx) >= TAU) for c in cells]


def selected(ref, rn, data, dn, models, cells_by_task, idx=None, ref_model="VLA-JEPA"):
    """Reference-selected success per model: mean over a task's kept conditions, tasks with a kept
    condition weighted equally (point values, or one value per bootstrap draw)."""
    num = {m: 0.0 for m in models}
    ntask = 0.0
    for t, cells in cells_by_task.items():
        it = None if idx is None else idx[t]
        flags = [(c, np.asarray(rate(ref, rn, (ref_model, t, c), it) >= TAU, dtype=float)) for c in cells]
        nk = sum(f for _, f in flags)
        has = np.asarray(nk > 0, dtype=float)
        safe = np.where(nk > 0, nk, 1.0)
        ntask = ntask + has
        for m in models:
            num[m] = num[m] + has * sum(f * rate(data, dn, (m, t, c), it) for c, f in flags) / safe
    with np.errstate(invalid="ignore", divide="ignore"):
        return {m: np.where(ntask > 0, num[m] / np.where(ntask > 0, ntask, 1.0), np.nan) for m in models}


def ci(x):
    x = x[~np.isnan(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def kendall(a, b):
    n = len(a)
    s = 0
    for i, j in itertools.combinations(range(n), 2):
        s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)


def main():
    rng = np.random.default_rng(SEED)
    idx = {t: rng.integers(0, STATES, size=(DRAWS, STATES)) for t in range(10)}
    out = {}

    c2, c2n = load(["C2_pinned_episodes.jsonl.gz"], {"state_default"})
    ten, tenn = load(["C3_pinned_episodes.jsonl.gz", "BREADTH_h10_pinned_episodes.jsonl.gz"], {"state_h10"})
    main_cells = {t: sorted(c for (m, tt, c) in c2 if m == "VLA-JEPA" and tt == t and c != STANDARD) for t in range(10)}
    orig = selected(c2, c2n, ten, tenn, MODELS, main_cells)

    # 1. Fresh reference rollouts.
    fr_file = PIN / "RB_refseed.jsonl.gz"
    if fr_file.exists():
        fr, frn = load(["RB_refseed.jsonl.gz"])
        keep_o = {(t, c) for t in range(10) for c in main_cells[t] if rate(c2, c2n, ("VLA-JEPA", t, c)) >= TAU}
        keep_f = {(t, c) for t in range(10) for c in main_cells[t] if rate(fr, frn, ("VLA-JEPA", t, c)) >= TAU}
        fresh = selected(fr, frn, ten, tenn, MODELS, main_cells)
        boot = selected(fr, frn, ten, tenn, MODELS, main_cells, idx)
        pairs = {}
        for a, b in itertools.combinations(MODELS, 2):
            lo, hi = ci(boot[a] - boot[b])
            pairs["%s|%s" % (a, b)] = dict(original=float(orig[a] - orig[b]), fresh=float(fresh[a] - fresh[b]), lo=lo, hi=hi)
        keys = list(itertools.combinations(MODELS, 2))
        dev = np.array([np.asarray(boot[a] - boot[b]) for a, b in keys])
        point = np.array([fresh[a] - fresh[b] for a, b in keys])
        dev = dev[:, ~np.isnan(dev).any(axis=0)]
        sd = dev.std(axis=1, ddof=1)
        crit = float(np.percentile(np.max(np.abs(dev - point[:, None]) / sd[:, None], axis=0), 95))
        for (a, b), x, s in zip(keys, point, sd):
            pairs["%s|%s" % (a, b)].update(sim_lo=float(x - crit * s), sim_hi=float(x + crit * s), sim_crit=crit)
        rates_o = [rate(c2, c2n, ("VLA-JEPA", t, c)) for t in range(10) for c in main_cells[t]]
        rates_f = [rate(fr, frn, ("VLA-JEPA", t, c)) for t in range(10) for c in main_cells[t]]
        out["fresh_reference"] = dict(kept_original=len(keep_o), kept_fresh=len(keep_f), kept_both=len(keep_o & keep_f),
                                      only_original=sorted(map(str, keep_o - keep_f)), only_fresh=sorted(map(str, keep_f - keep_o)),
                                      rate_correlation=float(np.corrcoef(rates_o, rates_f)[0, 1]),
                                      selected_fresh={m: float(fresh[m]) for m in MODELS}, pairs=pairs,
                                      sign_flips=sum(np.sign(v["original"]) != np.sign(v["fresh"]) for v in pairs.values()))

    # 2. Held-out placements.
    if (PIN / "RB_heldout_ref.jsonl.gz").exists() and (PIN / "RB_heldout_h10.jsonl.gz").exists():
        hr, hrn = load(["RB_heldout_ref.jsonl.gz"])
        hm, hmn = load(["RB_heldout_h10.jsonl.gz"])
        ho_cells = {t: sorted(c for (m, tt, c) in hr if m == "VLA-JEPA" and tt == t) for t in range(10)}
        ho = selected(hr, hrn, hm, hmn, MODELS, ho_cells)
        ho_b = selected(hr, hrn, hm, hmn, MODELS, ho_cells, idx)
        std = {m: np.mean([rate(ten, tenn, (m, t, STANDARD)) for t in range(10)]) for m in MODELS}
        std_b = {m: np.mean([rate(ten, tenn, (m, t, STANDARD), idx[t]) for t in range(10)], axis=0) for m in MODELS}
        orig_b = selected(c2, c2n, ten, tenn, MODELS, main_cells, idx)
        pairs = {}
        for a, b in itertools.combinations(MODELS, 2):
            row = {}
            for name, pt, bt in (("standard", std, std_b), ("selected_original", orig, orig_b), ("selected_heldout", ho, ho_b)):
                lo, hi = ci(bt[a] - bt[b])
                row[name] = dict(margin=float(pt[a] - pt[b]), lo=lo, hi=hi)
            pairs["%s|%s" % (a, b)] = row

        # Simultaneous two-sided 95% max-|T| intervals over the ten pairs (as Appendix E): each pair's
        # bootstrap deviation divided by its bootstrap standard deviation, critical value from the
        # maximum over pairs.
        for name, pt, bt in (("standard", std, std_b), ("selected_original", orig, orig_b), ("selected_heldout", ho, ho_b)):
            keys = list(itertools.combinations(MODELS, 2))
            dev = np.array([np.asarray(bt[a] - bt[b]) for a, b in keys])
            point = np.array([pt[a] - pt[b] for a, b in keys])
            ok = ~np.isnan(dev).any(axis=0)
            dev = dev[:, ok]
            sd = dev.std(axis=1, ddof=1)
            crit = float(np.percentile(np.max(np.abs(dev - point[:, None]) / sd[:, None], axis=0), 95))
            for (a, b), x, s in zip(keys, point, sd):
                pairs["%s|%s" % (a, b)][name].update(sim_lo=float(x - crit * s), sim_hi=float(x + crit * s), sim_crit=crit)

        def resolved(r):
            return r["lo"] > 0 or r["hi"] < 0

        def sim_resolved(r):
            return r["sim_lo"] > 0 or r["sim_hi"] < 0
        agree = dict(
            standard_resolved=sum(resolved(p["standard"]) for p in pairs.values()),
            original_resolved=sum(resolved(p["selected_original"]) for p in pairs.values()),
            heldout_resolved=sum(resolved(p["selected_heldout"]) for p in pairs.values()),
            original_order_holds_on_heldout=sum(np.sign(p["selected_original"]["margin"]) == np.sign(p["selected_heldout"]["margin"])
                                                for p in pairs.values()),
            standard_order_holds_on_heldout=sum(np.sign(p["standard"]["margin"]) == np.sign(p["selected_heldout"]["margin"])
                                                for p in pairs.values()),
            standard_sim_resolved=sum(sim_resolved(p["standard"]) for p in pairs.values()),
            original_sim_resolved=sum(sim_resolved(p["selected_original"]) for p in pairs.values()),
            heldout_sim_resolved=sum(sim_resolved(p["selected_heldout"]) for p in pairs.values()),
            standard_sim_resolved_holding=sum(sim_resolved(p["standard"]) and np.sign(p["standard"]["margin"]) == np.sign(p["selected_heldout"]["margin"])
                                              for p in pairs.values()),
            original_sim_resolved_holding=sum(sim_resolved(p["selected_original"]) and np.sign(p["selected_original"]["margin"]) == np.sign(p["selected_heldout"]["margin"])
                                              for p in pairs.values()))
        n_kept = sum(rate(hr, hrn, ("VLA-JEPA", t, c)) >= TAU for t in range(10) for c in ho_cells[t])
        out["heldout"] = dict(kept=int(n_kept), candidates=sum(len(v) for v in ho_cells.values()),
                              selected_heldout={m: float(ho[m]) for m in MODELS}, standard={m: float(std[m]) for m in MODELS},
                              selected_original={m: float(orig[m]) for m in MODELS}, pairs=pairs, agreement=agree)

    # 3. Checkpoint choice for adaptation.
    if (PIN / "RB_heldout_adapt.jsonl.gz").exists() and (PIN / "RB_heldout_ref.jsonl.gz").exists():
        ad, adn = load(["C4_pinned_episodes.jsonl.gz", "BREADTH_adaptation_pinned_episodes.jsonl.gz"],
                       {"adaptation_core", "adaptation_first50_updates_full", "adaptation_n200_updates_frozen",
                        "adaptation_rand50_epoch_frozen", "adaptation_rand50_epoch_full", "adaptation_rand50_updates_frozen",
                        "adaptation_rand50_updates_full"})
        ha, han = load(["RB_heldout_adapt.jsonl.gz"])
        hr, hrn = load(["RB_heldout_ref.jsonl.gz"])
        choice = {}
        for t in (0, 5, 8):
            cands = sorted({m for (m, tt, c) in ha if tt == t})
            keep_main = [c for c in main_cells[t] if rate(c2, c2n, ("VLA-JEPA", t, c)) >= TAU]
            keep_ho = [c for c in sorted(c for (m, tt, c) in hr if m == "VLA-JEPA" and tt == t)
                       if rate(hr, hrn, ("VLA-JEPA", t, c)) >= TAU]
            if not keep_ho:
                choice[t] = "no held-out condition kept"
                continue
            rows = {}
            for m in cands:
                rows[m] = dict(standard=float(rate(ad, adn, (m, t, STANDARD))),
                               selected=float(np.mean([rate(ad, adn, (m, t, c)) for c in keep_main])),
                               heldout=float(np.mean([rate(ha, han, (m, t, c)) for c in keep_ho])))
            by_std = max(cands, key=lambda m: (rows[m]["standard"], rows[m]["selected"]))
            by_sel = max(cands, key=lambda m: (rows[m]["selected"], rows[m]["standard"]))
            best = max(rows[m]["heldout"] for m in cands)
            choice[t] = dict(candidates=len(cands), kept_main=len(keep_main), kept_heldout=len(keep_ho),
                             pick_standard=by_std, pick_selected=by_sel,
                             heldout_of_pick_standard=rows[by_std]["heldout"], heldout_of_pick_selected=rows[by_sel]["heldout"],
                             best_heldout=best,
                             tau_standard_heldout=float(kendall([rows[m]["standard"] for m in cands], [rows[m]["heldout"] for m in cands])),
                             tau_selected_heldout=float(kendall([rows[m]["selected"] for m in cands], [rows[m]["heldout"] for m in cands])),
                             rows=rows)
        out["checkpoint_choice"] = choice

    (ROOT / "data" / "states_extra.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("pairs", "rows")} if isinstance(v, dict) else v
                      for k, v in out.items()}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
