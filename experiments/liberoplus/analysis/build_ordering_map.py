#!/usr/bin/env python3
"""Ordering-stability map: for every suite and every pair (i, j) of the ten configurations, the
between-policy difference D_ij(p) = S_i(p) - S_j(p) under each instruction condition p and the
contrast K_ij = D_ij(repaired) - D_ij(original), with instance-level bootstrap intervals.

    python3 build_ordering_map.py --tables-dir DIR --out ordering_map.json

Definitions:
  * each pair is scored on its common instances: those where both configurations have an outcome
    under both instructions (pairwise complete), so a pair's population does not depend on the
    other eight configurations;
  * B = 2,000 bootstrap resamples of those instances, the same resample applied to both policies
    and both conditions; 95% percentile interval = sorted draws at positions int(0.025 B) and
    int(0.975 B) - 1;
  * state 'i>j' if the interval excludes zero on the positive side, 'j>i' on the negative side,
    'unresolved' otherwise; a supported reversal is a pair whose original and repaired states are
    both resolved and differ;
  * the random stream is Python's random.Random(20260916), one randrange(n) per resampled instance.
    It is reproduced exactly, with numpy's MT19937 carrying the same state so that the 1.5 billion
    draws take seconds rather than minutes. Each pair starts at a fixed position of the stream
    (ordering_map_stream_offsets.json, counted in 32-bit words), so a pair's intervals depend only on
    its own records and not on the record counts of the pairs before it.

Input: eval_table_libero_plus_<suite>.csv under --tables-dir. Writes the map to --out and prints the
counts per suite.
"""
import argparse
import csv
import itertools
import json
import os
import random
from pathlib import Path

import numpy as np

SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
SHOW = {"libero_object": "Object", "libero_spatial": "Spatial", "libero_goal": "Goal", "libero_10": "Long"}
POL = ["pi0", "pi05", "smolvla", "smolvla_plus", "vlajepa", "molmoact2", "evo1", "xvla", "oft", "oftplus_sii"]
SMOL = {"smolvla", "smolvla_plus"}
B = 2000
SEED = 20260916
OFFSETS = json.loads((Path(__file__).resolve().parent / "ordering_map_stream_offsets.json").read_text())
UNIT = "instance-level percentile bootstrap, B=2000, same resample for both policies and both conditions"


class PythonRandomStream:
    """random.Random(seed).randrange(n), drawn in blocks, bit-for-bit.

    CPython draws randrange(n) as getrandbits(k) with k = n.bit_length(), rejecting values >= n, and
    getrandbits(k) for k <= 32 is the next 32-bit MT19937 output shifted right by 32 - k. numpy's
    MT19937 given the same 624-word key and position emits the same outputs."""

    def __init__(self, seed):
        key, pos = random.Random(seed).getstate()[1][:624], random.Random(seed).getstate()[1][624]
        self.bg = np.random.MT19937()
        self.bg.state = {"bit_generator": "MT19937",
                         "state": {"key": np.array(key, dtype=np.uint32), "pos": pos}}
        self.buf = np.empty(0, dtype=np.uint64)

    @classmethod
    def at_offsets(cls, seed, wanted):
        """{name: stream positioned `offset` words into the seed's stream}, in one forward pass."""
        base = cls(seed)
        done, out = 0, {}
        for name, off in sorted(wanted.items(), key=lambda kv: kv[1]):
            base.skip(off - done)
            done = off
            s = cls(seed)
            s.bg.state = base.bg.state
            out[name] = s
        return out

    def skip(self, words):
        """Discard the next `words` 32-bit outputs, as that many getrandbits calls would."""
        assert not self.buf.size
        while words:
            k = min(words, 1 << 23)
            self.bg.random_raw(k)
            words -= k

    def randrange(self, n, count):
        shift = np.uint64(32 - n.bit_length())
        parts, need = [], count
        while need:
            if not self.buf.size:
                self.buf = self.bg.random_raw(int(need * 1.1) + 4096).astype(np.uint64)
            vals = self.buf >> shift
            ok = np.flatnonzero(vals < n)
            if ok.size >= need:
                parts.append(vals[ok[:need]])
                self.buf = self.buf[ok[need - 1] + 1:]
                need = 0
            else:
                parts.append(vals[ok])
                self.buf = self.buf[:0]
                need -= ok.size
        return np.concatenate(parts).astype(np.int64)


def state(lo, hi):
    return "i>j" if lo > 0 else ("j>i" if hi < 0 else "unresolved")


def build(tables_dir, suites=SUITES, only=None):
    """The file's content. `suites` restricts it to some suites and `only` to some "i|j" pairs; every
    pair is drawn from its own offset, so a subset reproduces those entries of the full build exactly."""
    lo_at, hi_at = int(0.025 * B), int(0.975 * B) - 1
    out = {}
    if OFFSETS["seed"] != SEED:
        raise SystemExit("stream offsets were measured for another seed")
    streams = PythonRandomStream.at_offsets(SEED, {k: v for k, v in OFFSETS["offsets"].items()
                                                   if k.split("/")[0] in suites
                                                   and (only is None or k.split("/")[1] in only)})
    for suite in suites:
        path = Path(tables_dir) / ("eval_table_libero_plus_%s.csv" % suite)
        with path.open() as fh:
            rows = list(csv.DictReader(fh))

        def ok(r, c):
            return r.get(c) in ("0", "1") and r.get(c + "_cleanlang") in ("0", "1")

        res = {}
        for i, j in itertools.combinations(POL, 2):
            if only is not None and "%s|%s" % (i, j) not in only:
                continue
            common = [r for r in rows if ok(r, i) and ok(r, j)]
            n = len(common)
            if n == 0:
                continue
            d_orig = np.array([int(r[i]) - int(r[j]) for r in common], dtype=np.int64)
            d_rep = np.array([int(r[i + "_cleanlang"]) - int(r[j + "_cleanlang"]) for r in common], dtype=np.int64)
            idx = streams["%s/%s|%s" % (suite, i, j)].randrange(n, B * n).reshape(B, n)
            s0, s1 = d_orig[idx].sum(axis=1), d_rep[idx].sum(axis=1)
            boot = [(100.0 * s0) / n, (100.0 * s1) / n]
            boot.append(boot[1] - boot[0])
            p0, p1 = 100.0 * int(d_orig.sum()) / n, 100.0 * int(d_rep.sum()) / n
            point = [p0, p1, p1 - p0]
            rec = {}
            for k, name in enumerate(["shipped", "repaired", "K"]):
                v = np.sort(boot[k])
                lo, hi = float(v[lo_at]), float(v[hi_at])
                rec[name] = {"point": round(point[k], 2), "lo": round(lo, 2), "hi": round(hi, 2),
                             "state": state(lo, hi)}
            rec["n"] = n
            rec["reversal"] = (rec["shipped"]["state"] in ("i>j", "j>i")
                               and rec["repaired"]["state"] in ("i>j", "j>i")
                               and rec["shipped"]["state"] != rec["repaired"]["state"])
            res["%s|%s" % (i, j)] = rec
        out[suite] = res
    return {"unit": UNIT, "pairs": out}


def summary(d):
    """The counts the comparison section and its appendix print, per suite."""
    rows = []
    for suite in SUITES:
        pairs = d["pairs"][suite]
        smol = [k for k in pairs if set(k.split("|")) & SMOL]
        free = [k for k in pairs if not set(k.split("|")) & SMOL]
        big = [k for k, v in pairs.items() if abs(v["K"]["point"]) >= 10]
        rows.append({
            "suite": SHOW[suite], "pairs": len(pairs),
            "reversals": sum(v["reversal"] for v in pairs.values()),
            "reversal_pairs": sorted(k for k, v in pairs.items() if v["reversal"]),
            "K_resolved": sum(v["K"]["state"] != "unresolved" for v in pairs.values()),
            "unresolved_any": sum(v["shipped"]["state"] == "unresolved" or v["repaired"]["state"] == "unresolved"
                                  for v in pairs.values()),
            "resolved_both": sum(v["shipped"]["state"] != "unresolved" and v["repaired"]["state"] != "unresolved"
                                 for v in pairs.values()),
            "K_ge_10": len(big), "with_smol": len(smol),
            "K_ge_10_equals_smol_pairs": sorted(big) == sorted(smol),
            "free_max_absK": max(abs(pairs[k]["K"]["point"]) for k in free),
            "free_reversals": sum(pairs[k]["reversal"] for k in free),
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    work = os.environ.get("WORK_ROOT")
    results = os.path.join(work, "results") if work else None
    ap.add_argument("--tables-dir", default=results, required=not results,
                    help="directory holding eval_table_libero_plus_<suite>.csv (default $WORK_ROOT/results)")
    ap.add_argument("--out", default=os.path.join(results, "ordering_map.json") if results else None, required=not results,
                    help="output path (default $WORK_ROOT/results/ordering_map.json)")
    args = ap.parse_args()
    d = build(args.tables_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        json.dump(d, fh, indent=1)
    for r in summary(d):
        print("%-8s reversals %d %s | K resolved %d | resolved in both %d | unresolved in one %d | "
              "|K|>=10 %d (SmolVLA pairs %d, same set: %s) | 28 without: max |K| %.2f, reversals %d"
              % (r["suite"], r["reversals"], r["reversal_pairs"], r["K_resolved"], r["resolved_both"],
                 r["unresolved_any"], r["K_ge_10"], r["with_smol"], r["K_ge_10_equals_smol_pairs"],
                 r["free_max_absK"], r["free_reversals"]))


if __name__ == "__main__":
    main()
