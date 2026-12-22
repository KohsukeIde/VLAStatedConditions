"""Attribution of the instruction effect to length or to content.

    python3 padded_analyze.py --results $WORK_ROOT/results [--ids-dir DIR] [--out FILE]
    python3 padded_analyze.py --selftest

Three arms on the same 100 instances per suite, the same three replicate seeds, the same
per-instance seeding and the policies' default horizon:

  O = shipped   the instruction as the route builds it, metadata included
  R = repaired  the metadata removed
  P = padded    the repaired sentence plus as many neutral filler words as the repair removed

The banked effect is R - O. This run splits it: R - P is what neutral words of the same length
cost, and P - O is what the metadata's content costs at matched length. The unit of every interval
is the replicate, never the instance, which is the rule the confirmation already follows.

Inputs under --results: eval/pairedrng/<suite>/<policy>_r<rep>/<cond>/chunk_sel100/eval_info.json; the
roster pairedrng_ids_<suite>.json from --ids-dir (default: PAIREDRNG_IDS_DIR, else --results). Writes
the report to --out (default <results>/padded_analysis.md) and prints it.
"""
import argparse
import json
import math
import os
import statistics
import sys

def classify(rp, rp_lo, rp_hi, po, po_lo, po_hi, ro):
    """The decision rule, written once so it can be exercised without a simulator.

    A component is resolved when its replicate interval excludes zero. Which component is resolved
    decides the reading; if neither is, the question is whether the intervals are wide enough to
    hold the whole banked effect, in which case the arm is uninformative rather than negative.
    """
    rp_res = rp_lo > 0 or rp_hi < 0
    po_res = po_lo > 0 or po_hi < 0
    if rp_res and po_res:
        return "both contribute" if (rp > 0) == (po > 0) else "components disagree in sign"
    if rp_res:
        return "length alone"
    if po_res:
        return "content"
    if abs(rp_hi - rp_lo) >= abs(ro) and abs(po_hi - po_lo) >= abs(ro):
        return "uninformative at this replication"
    return "neither component resolved"


def _selftest():
    cases = [
        ((20, 10, 30, 2, -3, 7, 22), "length alone"),
        ((1, -4, 6, 21, 12, 30, 22), "content"),
        ((11, 4, 18, 11, 3, 19, 22), "both contribute"),
        ((5, -20, 30, 6, -19, 31, 22), "uninformative at this replication"),
        ((2, -1, 5, 3, -1, 7, 22), "neither component resolved"),
        ((12, 5, 19, -13, -20, -6, 22), "components disagree in sign"),
    ]
    for args, want in cases:
        got = classify(*args)
        assert got == want, (args, got, want)
    print("SELFTEST_PASS: %d cases" % len(cases))


if __name__ == "__main__" and "--selftest" in sys.argv:
    _selftest()
    raise SystemExit(0)


_ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
_default_results = os.path.join(os.environ["WORK_ROOT"], "results") if os.environ.get("WORK_ROOT") else "results"
_ap.add_argument("--results", default=_default_results, help="results directory (default: $WORK_ROOT/results)")
_ap.add_argument("--ids-dir", default=os.environ.get("PAIREDRNG_IDS_DIR"), help="directory of pairedrng_ids_<suite>.json (default: --results)")
_ap.add_argument("--out", help="report path (default: <results>/padded_analysis.md)")
_ap.add_argument("--selftest", action="store_true", help="exercise the decision rule and exit")
_a = _ap.parse_args()
RESULTS = _a.results
IDS_DIR = _a.ids_dir or RESULTS
OUT = _a.out or os.path.join(RESULTS, "padded_analysis.md")

ROOT = os.path.join(RESULTS, "eval", "pairedrng")
SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
SHOW = {"libero_object": "Object", "libero_spatial": "Spatial", "libero_goal": "Goal",
        "libero_10": "Long"}
POLICIES = ["smolvla", "smolvla_plus"]
REPS = [1, 2, 3]
ARMS = [("shipped", "O"), ("repaired", "R"), ("padded", "P")]

ROSTER = {}
for _s in SUITES:
    _r = json.load(open(os.path.join(IDS_DIR, "pairedrng_ids_%s.json" % _s)))
    ROSTER[_s] = set(int(i) for i in (_r["ids"] if isinstance(_r, dict) else _r))
    if len(ROSTER[_s]) != 100:
        raise SystemExit("roster %s holds %d ids, expected 100" % (_s, len(ROSTER[_s])))


def _outcome(v, where):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)) and v in (0, 1, 0.0, 1.0):
        return int(v)
    raise SystemExit("%s: outcome %r is neither a bool nor 0/1" % (where, v))


def load(suite, policy, rep, cond):
    """One cell, checked against the fixed roster. Absent returns None; a present cell
    that is incomplete or malformed stops the run rather than being silently averaged."""
    p = os.path.join(ROOT, suite, "%s_r%d" % (policy, rep), cond, "chunk_sel100", "eval_info.json")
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
        miss = sorted(ROSTER[suite] - set(out))
        extra = sorted(set(out) - ROSTER[suite])
        raise SystemExit("%s: roster mismatch, %d missing %s, %d unexpected %s"
                         % (p, len(miss), miss[:5], len(extra), extra[:5]))
    return out


def t95(n):
    return {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}.get(n, 1.96)


def interval(xs):
    """Mean and 95% t-interval over replicates."""
    if len(xs) < 2:
        return (statistics.mean(xs) if xs else float("nan")), float("nan"), float("nan")
    m = statistics.mean(xs)
    h = t95(len(xs)) * statistics.stdev(xs) / math.sqrt(len(xs))
    return m, m - h, m + h


missing = [(p, s, r, c) for p in POLICIES for s in SUITES for r in REPS for c, _ in ARMS
           if load(s, p, r, c) is None]
if missing:
    raise SystemExit("%d of %d cells absent, first: %s"
                     % (len(missing), len(POLICIES) * len(SUITES) * len(REPS) * len(ARMS),
                        missing[:4]))

lines = ["# Length-matched instruction control", "",
         "Three arms on one fixed population: O the shipped instruction, R the repair, P the repair",
         "padded back to the shipped length with neutral words. Every interval is a 95% t-interval",
         "over the three replicate seeds, on the paired difference computed within a replicate.", ""]

lines += ["## Per policy and suite", "",
          "| policy | suite | O % | R % | P % | R-O | R-P (length) | P-O (content) | length share |",
          "|---|---|---|---|---|---|---|---|---|"]

verdicts = {}
for pol in POLICIES:
    for suite in SUITES:
        per = {k: [] for k in ("O", "R", "P", "RO", "RP", "PO")}
        for rep in REPS:
            arm = {tag: load(suite, pol, rep, cond) for cond, tag in ARMS}
            ids = sorted(ROSTER[suite])
            rate = {t: 100.0 * sum(arm[t][i] for i in ids) / len(ids) for t in ("O", "R", "P")}
            for t in ("O", "R", "P"):
                per[t].append(rate[t])
            per["RO"].append(rate["R"] - rate["O"])
            per["RP"].append(rate["R"] - rate["P"])
            per["PO"].append(rate["P"] - rate["O"])
        ro, ro_lo, ro_hi = interval(per["RO"])
        rp, rp_lo, rp_hi = interval(per["RP"])
        po, po_lo, po_hi = interval(per["PO"])
        share = (rp / ro * 100.0) if abs(ro) > 1e-9 else float("nan")
        lines.append("| %s | %s | %.1f | %.1f | %.1f | %+.1f [%+.1f, %+.1f] | %+.1f [%+.1f, %+.1f] | %+.1f [%+.1f, %+.1f] | %.0f%% |"
                     % (pol, SHOW[suite], statistics.mean(per["O"]), statistics.mean(per["R"]),
                        statistics.mean(per["P"]), ro, ro_lo, ro_hi, rp, rp_lo, rp_hi,
                        po, po_lo, po_hi, share))
        verdicts[(pol, suite)] = dict(ro=(ro, ro_lo, ro_hi), rp=(rp, rp_lo, rp_hi),
                                      po=(po, po_lo, po_hi), share=share)

lines += ["", "## Attribution by the decision rule", "",
          "A component is *resolved* when its 95% replicate interval excludes zero. The rule fixed",
          "before any cell ran reads: length alone if R-P is resolved and positive while P-O is",
          "small; content if R-P covers zero while P-O carries the effect; both if both are resolved",
          "with the same sign; uninformative if both intervals are wide enough to hold the whole",
          "banked effect.", ""]

for (pol, suite), v in verdicts.items():
    rp, rp_lo, rp_hi = v["rp"]
    po, po_lo, po_hi = v["po"]
    ro = v["ro"][0]
    lines.append("- %s on %s: banked effect %+.1f, length %+.1f [%+.1f, %+.1f], content %+.1f [%+.1f, %+.1f] -- %s"
                 % (pol, SHOW[suite], ro, rp, rp_lo, rp_hi, po, po_lo, po_hi,
                    classify(rp, rp_lo, rp_hi, po, po_lo, po_hi, ro)))

lines += ["", "## What this does not settle", "",
          "Filler changes word count and word identity together, and a tokenizer may split the",
          "filler differently from the metadata. A null on R-P bounds the contribution of length at",
          "matched word count, not at matched token count. No outcome here changes the instruction",
          "effect itself, which is measured on the full population; this arm only attributes it."]

os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
