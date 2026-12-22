"""Analysis of the per-instance-seed paired confirmation.

    python3 pairedrng_analyze.py --results $WORK_ROOT/results [--ids-dir DIR] [--out FILE]

Inputs under --results: eval/pairedrng/<suite>/<policy>[_h10]_r<rep>/<cond>/chunk_sel100/eval_info.json
(per_task entries: task_id = instance, metrics.successes = [bool]) and, for the comparison with the
matrix on the same instances, eval_table_libero_plus_<suite>.csv. The roster pairedrng_ids_<suite>.json
is read from --ids-dir (default: PAIREDRNG_IDS_DIR, else --results). Writes the report to --out
(default <results>/pairedrng_analysis.md) and prints it.
"""
import argparse, csv, json, math, os, statistics, sys
from itertools import combinations

# Preserve the original report and filenames; opt in to the ten-model shipped-horizon report.
if '--all-models' in sys.argv:
    from pairedrng_all_models import main
    main([arg for arg in sys.argv[1:] if arg != '--all-models'])
    raise SystemExit(0)

_ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
_default_results = os.path.join(os.environ["WORK_ROOT"], "results") if os.environ.get("WORK_ROOT") else "results"
_ap.add_argument("--results", default=_default_results, help="results directory (default: $WORK_ROOT/results)")
_ap.add_argument("--ids-dir", default=os.environ.get("PAIREDRNG_IDS_DIR"), help="directory of pairedrng_ids_<suite>.json (default: --results)")
_ap.add_argument("--out", help="report path (default: <results>/pairedrng_analysis.md)")
_a = _ap.parse_args()
RESULTS = _a.results
IDS_DIR = _a.ids_dir or RESULTS
OUT = _a.out or os.path.join(RESULTS, "pairedrng_analysis.md")

ROOT = os.path.join(RESULTS, "eval", "pairedrng")
SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
POLICIES = ["pi0", "pi05", "smolvla", "smolvla_plus"]
HORIZONS = [("", 50), ("_h10", 10)]
REPS = [1, 2, 3]
COND = ["shipped", "repaired"]

ROSTER = {}
for _suite in SUITES:
    _r = json.load(open(os.path.join(IDS_DIR, "pairedrng_ids_%s.json" % _suite)))
    ROSTER[_suite] = set(int(i) for i in (_r["ids"] if isinstance(_r, dict) else _r))
    if len(ROSTER[_suite]) != 100:
        raise SystemExit("roster %s holds %d ids, expected 100" % (_suite, len(ROSTER[_suite])))


def _outcome(value, where):
    """A recorded outcome is a bool or exactly 0/1. Anything else is a defect, not a success."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    if isinstance(value, float) and value in (0.0, 1.0):
        return int(value)
    raise SystemExit("%s: outcome %r is neither a bool nor 0/1" % (where, value))


def load(suite, policy, hsuf, rep, cond):
    """Load one cell and verify it against the fixed roster. Returns None only when the
    cell is absent; every present cell must be complete and well formed or the run stops."""
    p = os.path.join(ROOT, suite, "%s%s_r%d" % (policy, hsuf, rep), cond, "chunk_sel100", "eval_info.json")
    if not os.path.isfile(p):
        return None
    out = {}
    for e in json.load(open(p)).get("per_task", []):
        succ = e.get("metrics", {}).get("successes", [])
        if not succ:
            continue
        tid = int(e["task_id"])
        if tid in out:
            raise SystemExit("%s: instance %d appears twice" % (p, tid))
        out[tid] = _outcome(succ[0], "%s instance %d" % (p, tid))
    if set(out) != ROSTER[suite]:
        missing = sorted(ROSTER[suite] - set(out)); extra = sorted(set(out) - ROSTER[suite])
        raise SystemExit("%s: roster mismatch, %d missing %s, %d unexpected %s"
                         % (p, len(missing), missing[:5], len(extra), extra[:5]))
    return out

def mcnemar_exact(b, c):
    """Two-sided exact McNemar p for discordant counts b (gained) and c (lost)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)

def t95(n):
    return {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}.get(n, 1.96)

def mean_se(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    m = statistics.mean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return m, se, len(xs)

absent = [(p, h, su, r, c)
          for p in POLICIES for _hs, h in HORIZONS for su in SUITES for r in REPS for c in COND
          if not os.path.isfile(os.path.join(ROOT, su, "%s%s_r%d" % (p, dict((h2, hs2) for hs2, h2 in HORIZONS)[h], r), c, "chunk_sel100", "eval_info.json"))]
if absent:
    raise SystemExit("%d of %d cells absent, first: %s"
                     % (len(absent), len(POLICIES) * len(HORIZONS) * len(SUITES) * len(REPS) * len(COND), absent[:3]))

lines = ["# Paired confirmation with per-instance seeds", ""]
delta = {}      # (policy, h, suite, rep) -> paired delta in points
cells_missing = []
lines.append("## 1. Per cell: paired difference (repaired minus shipped) on the same 100 instances")
lines.append("")
lines.append("| policy | horizon | suite | rep | n | shipped % | repaired % | delta | gained | lost | McNemar p |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
for policy in POLICIES:
    for hsuf, h in HORIZONS:
        for suite in SUITES:
            for rep in REPS:
                a = load(suite, policy, hsuf, rep, "shipped"); b = load(suite, policy, hsuf, rep, "repaired")
                if not a or not b:
                    cells_missing.append((policy, h, suite, rep)); continue
                ids = sorted(set(a) & set(b))
                if not ids:
                    cells_missing.append((policy, h, suite, rep)); continue
                sa = sum(a[i] for i in ids); sb = sum(b[i] for i in ids)
                g = sum(1 for i in ids if a[i] == 0 and b[i] == 1); l = sum(1 for i in ids if a[i] == 1 and b[i] == 0)
                d = 100.0 * (sb - sa) / len(ids)
                delta[(policy, h, suite, rep)] = d
                lines.append("| %s | %d | %s | %d | %d | %.1f | %.1f | %+.1f | %d | %d | %.3g |" % (
                    policy, h, suite, rep, len(ids), 100.0 * sa / len(ids), 100.0 * sb / len(ids), d, g, l, mcnemar_exact(g, l)))
lines.append("")
lines.append("## 2. Pooled over replicates (replicate-level SE, n = 3; 95% t-interval)")
lines.append("")
lines.append("| policy | horizon | suite | mean delta | SE | 95% interval | n reps |")
lines.append("|---|---|---|---|---|---|---|")
pooled = {}
for policy in POLICIES:
    for hsuf, h in HORIZONS:
        for suite in SUITES:
            m, se, n = mean_se([delta.get((policy, h, suite, r)) for r in REPS])
            if m is None:
                continue
            pooled[(policy, h, suite)] = (m, se, n)
            lo, hi = (m - t95(n) * se, m + t95(n) * se) if n > 1 else (float("nan"), float("nan"))
            lines.append("| %s | %d | %s | %+.1f | %.1f | [%+.1f, %+.1f] | %d |" % (policy, h, suite, m, se, lo, hi, n))
lines.append("")
lines.append("## 3. Pooled over suites (suite-level SE, n = 4)")
lines.append("")
lines.append("| policy | horizon | mean over suites | SE | 95% interval |")
lines.append("|---|---|---|---|---|")
for policy in POLICIES:
    for hsuf, h in HORIZONS:
        m, se, n = mean_se([pooled.get((policy, h, s), (None,))[0] for s in SUITES])
        if m is None:
            continue
        lines.append("| %s | %d | %+.1f | %.1f | [%+.1f, %+.1f] |" % (policy, h, m, se, m - t95(n) * se, m + t95(n) * se))
lines.append("")
lines.append("## 4. Interaction I = delta(h=10) minus delta(h=50), per replicate then pooled (n = 3)")
lines.append("")
lines.append("| policy | suite | I per rep | mean I | SE | 95% interval |")
lines.append("|---|---|---|---|---|---|")
for policy in POLICIES:
    for suite in SUITES:
        Is = []
        for r in REPS:
            a = delta.get((policy, 10, suite, r)); b = delta.get((policy, 50, suite, r))
            if a is not None and b is not None:
                Is.append(a - b)
        m, se, n = mean_se(Is)
        if m is None:
            continue
        lines.append("| %s | %s | %s | %+.1f | %.1f | [%+.1f, %+.1f] |" % (
            policy, suite, ", ".join("%+.1f" % x for x in Is), m, se, m - t95(n) * se, m + t95(n) * se))
lines.append("")
lines.append("## 5. Replicate agreement within one arm (per-instance, pairs of replicates)")
lines.append("")
lines.append("| policy | horizon | suite | condition | agreement % (mean over replicate pairs) |")
lines.append("|---|---|---|---|---|")
for policy in POLICIES:
    for hsuf, h in HORIZONS:
        for suite in SUITES:
            for cond in COND:
                runs = [load(suite, policy, hsuf, r, cond) for r in REPS]
                runs = [x for x in runs if x]
                if len(runs) < 2:
                    continue
                ag = []
                for x, y in combinations(runs, 2):
                    ids = sorted(set(x) & set(y))
                    if ids:
                        ag.append(100.0 * sum(1 for i in ids if x[i] == y[i]) / len(ids))
                if ag:
                    lines.append("| %s | %d | %s | %s | %.1f |" % (policy, h, suite, cond, statistics.mean(ag)))
lines.append("")
lines.append("## 6. Comparison with the matrix on the same instances (matrix: shared chunk grid, process seed)")
lines.append("")
lines.append("| policy | horizon | suite | matrix delta on these instances | confirmation mean delta |")
lines.append("|---|---|---|---|---|")
for suite in SUITES:
    tpath = os.path.join(RESULTS, "eval_table_libero_plus_%s.csv" % suite)
    if not os.path.isfile(tpath):
        continue
    rows = {int(r["instance"]): r for r in csv.DictReader(open(tpath))}
    sel = json.load(open(os.path.join(IDS_DIR, "pairedrng_ids_%s.json" % suite)))["ids"]
    for policy in POLICIES:
        for hsuf, h in HORIZONS:
            col = policy + hsuf
            ids = [i for i in sel if rows.get(i, {}).get(col) in ("0", "1") and rows.get(i, {}).get(col + "_cleanlang") in ("0", "1")]
            if not ids:
                continue
            md = 100.0 * (sum(int(rows[i][col + "_cleanlang"]) for i in ids) - sum(int(rows[i][col]) for i in ids)) / len(ids)
            cm = pooled.get((policy, h, suite), (None,))[0]
            lines.append("| %s | %d | %s | %+.1f (n=%d) | %s |" % (policy, h, suite, md, len(ids), "%+.1f" % cm if cm is not None else "pending"))
lines.append("")
if cells_missing:
    lines.append("Cells without both arms yet: %d of 96 (policy, horizon, suite, rep) combinations: %s" % (
        len(cells_missing), "; ".join("%s h%d %s r%d" % c for c in cells_missing[:20])))
text = "\n".join(lines) + "\n"
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
open(OUT, "w").write(text)
print(text)
