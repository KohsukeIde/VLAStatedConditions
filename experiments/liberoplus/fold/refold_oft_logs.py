#!/usr/bin/env python3
"""Fold the OpenVLA-OFT and OpenVLA-OFT+ LIBERO-Plus outcomes from the per-process records.

What the records are
--------------------
Both OFT routes run through the published OpenVLA-OFT evaluator (oft/oft_eval_range.py), one
process per chunk of instances. The process appends its stdout to one log per (label, suite,
condition, instance range), ``outputs/logs/oftp_<label>_plus_<suite>_<condition>_<a>_<b>.log``,
and writes one outcome file ``results/eval_oft/plus/<suite>/<label>/<condition>/chunk_<a>_<b>/EVAL-...-<T>.txt``.
Inside one process the log carries, in order:

* ``OFT_RANGE first=<i> last=<j>``: the instance range the process was handed;
* ``config.json.back.<B>``: written while the model loads, about a second after the process starts
  (the evaluator prints it for a local checkpoint directory);
* ``Logging to local log file: ...EVAL-...-<T>.txt`` and, per episode, a rollout path
  ``rollouts/.../<T>--openvla_oft--episode=<k>--success=<True|False>...``, followed by
  ``Success: <True|False>``.

``T`` is the evaluator's DATE_TIME, fixed when the process imports the evaluator and before any
rollout. It names the process: its outcome file, its videos and its rollout lines all carry it.

Why the fold keys on the process, not on line order
---------------------------------------------------
A fold that reads each log by position (an ``OFT_RANGE`` line sets the current instance, the next
``Success:`` line is credited to it) is correct only when one process writes to a log at a time.
When the same chunk is run twice and both processes append to one log at once, their lines
interleave, a ``Success:`` line can be credited to the other process's instance, and the second
``Success:`` after one ``OFT_RANGE`` is dropped. The position fold is kept here only as a check.

The rule this script applies
----------------------------
1. Identity. Each rollout is attached to an instance, never by its position in the log. Two
   independent identifiers are used, and they must agree.
   * The variant's original sentence. This is the filename-derived instruction, with its
     perturbation parameters, that the benchmark hands the policy on the original condition.
     - Original condition: it is the ``Task:`` sentence in the process's own EVAL file.
     - Repaired condition: the model receives the base task sentence, which many variants share,
       so the base sentence alone is never used as a key. The key is the original that the process
       printed just before repairing it (``INSTRUCTION_REPAIRED``). That line lies between the
       process's EVAL-file line and the next process's, and is used only when there is exactly one
       per rollout of the process.
     - Language family: the repair leaves the sentence unchanged, so the EVAL ``Task:`` text is the
       original.
     Within a 16-instance chunk the original sentence is unique for all but a few pairs of
     rewritten-language variants with the same rewritten sentence and different language ids.
   * The variant index on the process's own ``OFT_RANGE`` line, reached through the process stamps:
     - the k-th ``OFT_RANGE`` line of a log pairs with its k-th config-backup line, since both reach
       the log in real time about a second apart;
     - a rollout's ``T`` goes to the process whose backup stamp ``B`` is nearest at or after it
       (``0 <= B - T``), each ``B`` used once;
     - the k-th rollout of a range process is instance ``first + k``.
   By default (``--key text``) a rollout is identified by its sentence where the sentence names one
   instance of the chunk, and by the variant index where the sentence is shared. ``--key index``
   uses the index for every rollout, with the text as a check. The fold stops if the two identifiers
   disagree for any rollout. It also stops if the key actually used names more than one instance
   within a chunk, or if two instances of a chunk share the compound key (the sentence, plus the
   index where the sentence is shared).
2. Aggregation. For every instance and condition, the outcome comes from the process with the
   earliest ``T`` among the processes that produced an outcome for it. ``T`` is fixed before the
   rollout, so the choice never looks at an outcome. Later processes are repeats and are used only
   for the agreement statistic. This is the first-record rule, applied to the process start rather
   than to the order in which lines reached the log.
3. Checks, all of which must pass before anything is written:
   * When the tables already carry the OFT columns, they must equal either the position fold or
     the identity fold of these records (the state before or after a refold); anything else means
     the records are not the ones the columns were folded from. Tables without the columns are a
     fresh fold.
   * Every linked outcome equals the outcome in the EVAL file named by the same ``T``.
   * Every rollout's recorded sentence matches the instance it is attached to.
   * Every EVAL file that holds an outcome has that outcome in its chunk's log.
   * Every near tie in the stamp link is either settled by the sentence or could not change a
     folded outcome.

Usage
-----
Reduce the raw logs and EVAL files under WORK_ROOT to the event stream this fold needs, plus a
manifest with each log's sha256 (the stream repeats the hashes)::

    python3 refold_oft_logs.py extract --root "$WORK_ROOT" --out-dir "$WORK_ROOT/results/oft_logs"

Fold (checks and prints; --write adds or rewrites the four OFT columns, <label> and
<label>_cleanlang for oft and oftplus_sii, in eval_table_libero_plus_<suite>.csv under
--tables-dir, and writes oft_paired_counts.csv and per_instance.csv.gz under --out-dir)::

    python3 refold_oft_logs.py fold --events-dir "$WORK_ROOT/results/oft_logs" \\
        --tables-dir "$WORK_ROOT/results" --labels-dir "$WORK_ROOT/results" \\
        --out-dir "$WORK_ROOT/results" --write

Every directory defaults to the corresponding place under $WORK_ROOT/results.
"""
import argparse
import csv
import datetime
import glob
import gzip
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]
LABELS = {"oft": "oft", "oftplus_sii": "oftplus"}          # log label -> short policy key
CONDS = ("shipped", "repaired")
COL = {"shipped": "", "repaired": "_cleanlang"}             # condition -> column suffix
LOGPAT = re.compile(r"^oftp_(?P<label>oft|oftplus_sii)_plus_(?P<suite>libero_[a-z0-9]+)_"
                    r"(?P<cond>shipped|repaired)_(?P<first>\d+)_(?P<last>\d+)\.log(?P<old>\.regexdefect)?$")
# The metadata-based repair (identity for the language family, encoding cut otherwise), as the
# evaluation applies it.
ENC = re.compile(r"\s+(view|initstate|noise|level\d+|sample\d+|table|tb|light|add|language)\b.*$", re.I)


# ---------------------------------------------------------------------------------------------
# extract: raw logs and outcome files -> event stream (read-only on the run directory)
# ---------------------------------------------------------------------------------------------
R_RANGE = re.compile(r"OFT_RANGE first=(\d+) last=(\d+)")
R_BACK = re.compile(r"config\.json\.back\.(\d{8})_(\d{6})")
R_MP4 = re.compile(r"rollouts/\d{4}_\d\d_\d\d/(\d{4})_(\d\d)_(\d\d)-(\d\d)_(\d\d)_(\d\d)--openvla_oft--"
                   r"episode=(\d+)--success=(True|False)")
R_SUCC = re.compile(r"Success: (True|False)")
R_EVALTOK = re.compile(r"EVAL-.*?-(\d{4})_(\d\d)_(\d\d)-(\d\d)_(\d\d)_(\d\d)\.txt")
R_RETRY = re.compile(r"^RETRY instance (\d+) attempt (\d+)")
R_REPAIRED = re.compile(r"INSTRUCTION_REPAIRED (['\"])(.*?)\1 -> ")


def extract(root, out):
    """Write the event stream for every OFT log and EVAL file under `root` to the text stream `out`.
    Returns the list of (log name, sha256) pairs for the manifest."""
    root = Path(root)
    w = out.write
    manifest = []
    names = sorted(os.listdir(root / "outputs" / "logs")) if (root / "outputs" / "logs").is_dir() else []
    for name in names:
        m = LOGPAT.match(name)
        if not m:
            continue
        raw = (root / "outputs" / "logs" / name).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        manifest.append((name, sha))
        w("L\t%s\t%s\t%d\t%d\n" % (name, sha, len(raw), 1 if m["old"] else 0))
        lines = raw.decode("utf-8", errors="ignore").splitlines()
        for n, line in enumerate(lines, 1):
            r = R_RANGE.search(line)
            if r:
                w("R\t%d\t%s\t%s\n" % (n, r.group(1), r.group(2)))
                continue
            b = R_BACK.search(line)
            if b:
                w("B\t%d\t%s%s\n" % (n, b.group(1), b.group(2)))
            if "Logging to local log file:" in line:
                joined = "".join(x.strip() for x in lines[n - 1:n + 8])
                t = R_EVALTOK.search(joined)
                w("G\t%d\t%s\n" % (n, "".join(t.groups()) if t else "?"))
            mp = R_MP4.search(line)
            if mp:
                g = mp.groups()
                w("M\t%d\t%s\t%s\t%d\n" % (n, "".join(g[:6]), g[6], 1 if g[7] == "True" else 0))
            s = R_SUCC.search(line)
            if s:
                w("S\t%d\t%d\n" % (n, 1 if s.group(1) == "True" else 0))
            y = R_RETRY.match(line)
            if y:
                w("Y\t%d\t%s\t%s\n" % (n, y.group(1), y.group(2)))
            ir = R_REPAIRED.search(line)
            if ir:
                w("I\t%d\t%s\n" % (n, " ".join(ir.group(2).split())))
    for path in sorted(glob.glob(str(root / "results" / "eval_oft" / "plus" / "libero_*" / "*" / "*" / "chunk_*" / "EVAL-*.txt"))):
        parts = Path(path).parts
        suite, label, cond, chunk = parts[-5], parts[-4], parts[-3], parts[-2]
        if label not in LABELS:
            continue
        t = re.search(r"(\d{4})_(\d\d)_(\d\d)-(\d\d)_(\d\d)_(\d\d)\.txt$", path)
        txt = Path(path).read_text(errors="ignore")
        tasks = [" ".join(x.split()) for x in re.findall(r"^Task: (.*)$", txt, re.M)]
        outs = "".join("1" if x == "True" else "0" for x in re.findall(r"^Success: (True|False)", txt, re.M))
        w("E\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" % (label, suite, cond, chunk, "".join(t.groups()), outs or "-",
                                               " | ".join(tasks)))
    return manifest


def extract_to_dir(root, out_dir):
    """events.tsv.gz plus MANIFEST.sha256 (one `<sha256>  <log name>` line per log) under out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    manifest = extract(root, buf)
    with gzip.GzipFile(out_dir / "events.tsv.gz", "wb", mtime=0) as fh:
        fh.write(buf.getvalue().encode())
    (out_dir / "MANIFEST.sha256").write_text(
        "# sha256 of the OpenVLA-OFT / OFT+ LIBERO-Plus process logs under outputs/logs; events.tsv.gz repeats each hash.\n"
        + "".join("%s  %s\n" % (sha, name) for name, sha in manifest))
    print("extracted %d log(s) -> %s" % (len(manifest), out_dir))


# ---------------------------------------------------------------------------------------------
# fold
# ---------------------------------------------------------------------------------------------
def tsec(tok):
    return datetime.datetime.strptime(tok, "%Y%m%d%H%M%S").timestamp()


def read_events(path):
    logs, evals = [], []
    cur = None
    with gzip.open(path, "rt") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            k = f[0]
            if k == "L":
                m = LOGPAT.match(f[1])
                cur = dict(name=f[1], sha=f[2], size=int(f[3]), superseded=f[4] == "1",
                           label=m["label"], suite=m["suite"], cond=m["cond"],
                           first=int(m["first"]), last=int(m["last"]), ev=[])
                logs.append(cur)
            elif k == "E":
                evals.append(dict(label=f[1], suite=f[2], cond=f[3], chunk=f[4], tok=f[5],
                                  outs="" if f[6] == "-" else f[6], tasks=f[7].split(" | ") if f[7] else []))
            else:
                cur["ev"].append((k, int(f[1]), f[2:]))
    return logs, evals


def position_fold(log):
    """The line-order reader: an OFT_RANGE line sets the instance, the next Success line is credited."""
    got = defaultdict(list)
    cur = end = None
    for k, _, a in log["ev"]:
        if k == "R":
            cur, end = int(a[0]), int(a[1])
            if not (log["first"] <= cur <= end <= log["last"]):
                cur = end = None
        elif k == "S" and cur is not None:
            got[cur].append(int(a[0]))
            cur = cur + 1 if cur < end else None
    return got


def identity_fold(log, stats):
    """Attach each rollout to its own process by the process's stamps; see the module docstring.

    Returns the rollouts as (instance, T, k, outcome) and the near ties, the stamps whose nearest
    process was within five seconds of another candidate, with the other candidate, so the caller can
    say whether any of them could change an outcome.
    """
    # Every process prints its OFT_RANGE line and, about a second later, its config-backup line.
    # Both kinds of line reach the log in real time, so the k-th OFT_RANGE belongs with the k-th
    # backup line. That pairing can only fail when two processes start within the same second.
    # Those starts are counted as overlapping, and the near-tie check below covers them.
    rs = [(n, int(a[0]), int(a[1])) for k, n, a in log["ev"] if k == "R"]
    bs = [(n, a[0]) for k, n, a in log["ev"] if k == "B"]
    if len(rs) != len(bs):
        raise SystemExit("%s has %d OFT_RANGE lines and %d backup lines" % (log["name"], len(rs), len(bs)))
    procs = [dict(b=b, bsec=tsec(b), rline=r[0], first=r[1], last=r[2]) for r, (_, b) in zip(rs, bs)]
    depth = 0
    for k, n, a in log["ev"]:
        if k in ("R", "B"):
            depth += 1 if k == "R" else -1
            stats["overlapping_starts"] += depth > 1
    stats["shared_backup_stamps"] += len(procs) - len({p["b"] for p in procs})
    # distinct process stamps T in start order; ties by the line on which the process names its file
    firstline = {}
    for k, n, a in log["ev"]:
        if k in ("G", "M") and a[0] != "?" and a[0] not in firstline:
            firstline[a[0]] = n
    mtoks = {a[0] for k, n, a in log["ev"] if k == "M"}
    link, claimed, ties = {}, set(), []
    for t in sorted(mtoks, key=lambda x: (x, firstline[x])):
        ts = tsec(t)
        cands = sorted(((p["bsec"] - ts, p["rline"], j) for j, p in enumerate(procs)
                        if j not in claimed and 0 <= p["bsec"] - ts <= 120))
        if not cands:
            raise SystemExit("rollout stamp %s in %s has no process" % (t, log["name"]))
        link[t] = cands[0][2]
        claimed.add(cands[0][2])
        stats["max_lag_s"] = max(stats["max_lag_s"], int(cands[0][0]))
        if len(cands) > 1 and cands[1][0] - cands[0][0] < 5:
            ties.append((t, cands[0][2], cands[1][2]))
    seen, out = Counter(), []
    spans = defaultdict(lambda: [None, None])
    for k, n, a in log["ev"]:
        if k != "M":
            continue
        t = a[0]
        p = procs[link[t]]
        inst = p["first"] + seen[t]
        seen[t] += 1
        if not (p["first"] <= inst <= p["last"] and log["first"] <= inst <= log["last"]):
            raise SystemExit("rollout %d of %s falls outside its range in %s" % (seen[t], t, log["name"]))
        out.append((inst, t, seen[t] - 1, int(a[2])))
        spans[t] = [p["rline"], n]
    iv = sorted(spans.values())
    if any(iv[i + 1][0] < iv[i][1] for i in range(len(iv) - 1)):
        stats["interleaved_logs"] += 1
    stats["near_tie_links"] += len(ties)
    holder = {j: t for t, j in link.items()}
    tie_info = [(t, procs[j1], procs[j2], holder.get(j2)) for t, j1, j2 in ties]
    # The repaired arm prints the instance's original sentence (INSTRUCTION_REPAIRED) right after the
    # process names its outcome file (the G line). The originals between one G line and the next are
    # that process's, and they are used only when there is exactly one per rollout of the process.
    # Anything else means two processes wrote between the lines, and the original is left unused.
    irs, cur = defaultdict(list), None
    for k, n, a in log["ev"]:
        if k == "G":
            cur = a[0]
        elif k == "I" and cur is not None:
            irs[cur].append(a[0])
    nroll = Counter(t for _, t, _, _ in out)
    irs = {t: v for t, v in irs.items() if len(v) == nroll.get(t, -1)}
    return out, link, tie_info, irs


def expected_instruction(label_row, cond):
    lang = " ".join(label_row["language"].split())
    if cond == "shipped" or "language" in label_row["factor"]:
        return lang
    return ENC.sub("", lang).strip()


def fold(events_dir, tables_dir, labels_dir, out_dir, write, key_mode="text"):
    events_dir, tables_dir, labels_dir, out_dir = Path(events_dir), Path(tables_dir), Path(labels_dir), Path(out_dir)
    logs, evals = read_events(events_dir / "events.tsv.gz")
    suites = [s for s in SUITES if (tables_dir / ("eval_table_libero_plus_%s.csv" % s)).is_file()]
    missing = sorted({l["suite"] for l in logs} - set(suites))
    if missing:
        raise SystemExit("no eval_table_libero_plus_<suite>.csv under %s for %s; run fold/build_eval_table.py first"
                         % (tables_dir, missing))
    labels = {s: {int(r["instance"]): r for r in csv.DictReader((labels_dir / ("labels_%s.csv" % s)).open())}
              for s in suites}
    tables = {s: list(csv.DictReader((tables_dir / ("eval_table_libero_plus_%s.csv" % s)).open())) for s in suites}
    evix = {(e["label"], e["suite"], e["cond"], e["chunk"], e["tok"]): e for e in evals}

    # manifest agreement, when the extract left a manifest next to the stream
    manifest = events_dir / "MANIFEST.sha256"
    if manifest.is_file():
        man = {}
        for line in manifest.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                h, p = line.split(None, 1)
                man[Path(p.strip()).name] = h
        bad = [l["name"] for l in logs if man.get(l["name"]) != l["sha"]]
        assert not bad, "event stream and manifest disagree for %s" % bad[:3]

    stats = defaultdict(Counter)
    pos = defaultdict(dict)                     # (label,suite,cond) -> inst -> first outcome (position rule)
    pos_all = defaultdict(lambda: defaultdict(list))
    ident = defaultdict(lambda: defaultdict(list))  # key -> inst -> [(T, k, outcome, chunk)]
    info = {}                                   # (key, chunk, T, k) -> (instance, text candidates)
    overrides = []
    all_ties = []
    ev_by_chunk = defaultdict(dict)
    for (lab, su, co, ch, t), e in evix.items():
        ev_by_chunk[(lab, su, co, ch)][t] = e
    norm = lambda x: " ".join(x.split())
    for log in logs:
        key = (log["label"], log["suite"], log["cond"])
        chunk = "chunk_%d_%d" % (log["first"], log["last"])
        if log["superseded"]:
            continue
        for i, v in position_fold(log).items():
            pos[key][i] = v[0]
            pos_all[key][i].extend(v)
        rows, link, ties, irs = identity_fold(log, stats[key])
        all_ties.extend((key, log["name"], t, p1, p2, t2) for t, p1, p2, t2 in ties)
        lab_rows = labels[log["suite"]]
        span = [i for i in range(log["first"], log["last"] + 1) if i in lab_rows]
        by_orig, by_recv = defaultdict(list), defaultdict(list)
        for i in span:
            by_orig[norm(lab_rows[i]["language"])].append(i)
            by_recv[expected_instruction(lab_rows[i], log["cond"])].append(i)
        evs = ev_by_chunk[(log["label"], log["suite"], log["cond"], chunk)]
        used = defaultdict(set)                   # the key a rollout was identified by -> instances
        for inst_stamp, t, k, o in rows:
            e = evs.get(t)
            if e is None or len(e["outs"]) <= k or int(e["outs"][k]) != o:
                raise SystemExit("rollout %s/%d in %s does not match its EVAL file" % (t, k, log["name"]))
            received = e["tasks"][k]
            # The text key is the variant's original, filename-derived sentence, which carries the
            # perturbation parameters. The original condition sends it to the model, so it is in the
            # process's EVAL file. The repaired condition sends the base sentence, which many variants
            # share, so there the key is the original the process printed before repairing it. For
            # the language family the repair is the identity, and the EVAL text is the original. The
            # base sentence alone is never used as a key.
            if t in irs:
                src, text = "printed original", irs[t][k]
                cands = [i for i in by_orig.get(text, []) if expected_instruction(lab_rows[i], log["cond"]) == received]
            elif received in by_orig:
                src, text = "EVAL original", received
                cands = [i for i in by_orig[received] if expected_instruction(lab_rows[i], log["cond"]) == received]
            else:
                src, text = "missing (base sentence only)", received
                cands = list(by_recv.get(received, []))
            stats[key]["key: " + src] += 1
            if not cands or inst_stamp not in cands:
                raise SystemExit("rollout %s/%d in %s: its text key and its variant index disagree" % (t, k, log["name"]))
            if len(cands) == 1 and cands[0] != inst_stamp:
                overrides.append((key, log["name"], t, inst_stamp, cands[0]))
            if key_mode == "index" or len(cands) > 1:
                # the variant index from the process's own OFT_RANGE line, reached through its stamps
                inst, used_key = inst_stamp, (text, inst_stamp)
                stats[key]["identified_by_stamp"] += 1
                stats[key]["key collides within chunk"] += len(cands) > 1
            else:
                inst, used_key = cands[0], (text,)
                stats[key]["identified_by_text"] += 1
            used[used_key].add(inst)
            ident[key][inst].append((t, k, o, chunk))
            info[(key, chunk, t, k)] = (inst, cands)
            stats[key]["linked_outcomes"] += 1
        # the key actually used must name one instance within the chunk
        clash = {kk: v for kk, v in used.items() if len(v) > 1}
        if clash:
            raise SystemExit("key not unique within %s: %s" % (log["name"], list(clash.items())[:3]))
        # and no two instances of the chunk may share a key once the variant index is added where the
        # sentence collides
        compound = [(norm(lab_rows[i]["language"]),) + ((i,) if len(by_orig[norm(lab_rows[i]["language"])]) > 1 else ())
                    for i in span]
        assert len(set(compound)) == len(span), "compound key not unique within %s" % log["name"]
        stats[key]["instances sharing an original sentence"] += sum(len(v) for v in by_orig.values() if len(v) > 1)
        # every EVAL outcome in this chunk is in the log
        missing = [t for t, e in evs.items() if e["outs"] and t not in link]
        if missing:
            raise SystemExit("EVAL files %s in %s have no rollout line in the log" % (missing[:3], chunk))

    # the identity fold: earliest process start wins, never the outcome
    new = defaultdict(dict, {key: {i: sorted(v)[0][2] for i, v in d.items()} for key, d in ident.items()})
    chosen = defaultdict(dict, {key: {i: sorted(v)[0] for i, v in d.items()} for key, d in ident.items()})

    # check 1: when the tables carry the OFT columns, the records must be the ones the columns were
    # folded from: the columns equal the position fold of these records before a refold and the
    # identity fold after it. Tables without the columns are a fresh fold.
    state = Counter()
    for s in suites:
        cols_present = set(tables[s][0].keys()) if tables[s] else set()
        for lab in LABELS:
            for c in CONDS:
                col = lab + COL[c]
                if col not in cols_present:
                    state["columns absent (fresh fold)"] += 1
                    continue
                shipped = {int(r["instance"]): int(r[col]) for r in tables[s] if r.get(col, "") != ""}
                p_, n_ = pos[(lab, s, c)], new[(lab, s, c)]
                if p_ == n_ and shipped == p_:
                    state["both folds agree"] += 1
                elif shipped == n_:
                    state["identity fold (refolded)"] += 1
                elif shipped == p_:
                    state["position fold (not yet refolded)"] += 1
                else:
                    raise SystemExit("%s %s matches neither the position fold nor the identity fold of the "
                                     "records: the records are not the ones the column was folded from" % (s, col))
    print("columns on disk (%d): " % (4 * len(suites)) + ", ".join("%s %d" % kv for kv in sorted(state.items())))

    # near ties: would linking the stamp to the runner-up process change any folded outcome?
    # A near tie matters only if linking the stamp to the runner-up would also pass the task-text check
    # and would change a folded outcome. Rollouts are swapped between the two processes, within this
    # log's chunk only.
    consequential, text_resolved = [], 0
    for key, name, t, p1, p2, t2 in all_ties:
        m = LOGPAT.match(name)
        chunk = "chunk_%s_%s" % (m["first"], m["last"])
        mine = [(kk, v) for kk, v in info.items() if kk[0] == key and kk[1] == chunk and kk[2] in (t, t2)]
        if all(len(v[1]) == 1 for _, v in mine):
            text_resolved += 1
            continue
        alt = {i: list(v) for i, v in ident[key].items()}
        touched, possible = set(), True
        for stamp, dest in ((t, p2), (t2, p1)):
            if stamp is None:
                continue
            for i in list(alt):
                for x in [x for x in alt[i] if x[0] == stamp and x[3] == chunk]:
                    j = dest["first"] + x[1]
                    possible &= j in info[(key, chunk, stamp, x[1])][1]
                    alt[i].remove(x)
                    alt.setdefault(j, []).append(x)
                    touched |= {i, j}
        if not possible:
            text_resolved += 1
            continue
        for i in sorted(touched):
            a0 = sorted(alt[i])[0][2] if alt.get(i) else None
            if a0 != new[key].get(i):
                consequential.append((key, name, t, i, new[key].get(i), a0))
    stats_tot = Counter()
    for c in stats.values():
        stats_tot.update(c)
    print("records: %d logs (%d superseded, not folded); %d rollouts linked; interleaved logs %d; "
          "overlapping starts %d; shared backup stamps %d; largest stamp lag %d s; near-tie links %d "
          "(%d settled by the task text); instance outcomes an unsettled tie could change: %d"
          % (len(logs), sum(l["superseded"] for l in logs), stats_tot["linked_outcomes"],
             stats_tot["interleaved_logs"], stats_tot["overlapping_starts"], stats_tot["shared_backup_stamps"],
             max([c["max_lag_s"] for c in stats.values()] or [0]), stats_tot["near_tie_links"], text_resolved,
             len(consequential)))
    print("identity: %d rollouts identified by their original sentence, %d by the variant index from their "
          "OFT_RANGE line (%s); sentence and index disagree %d times"
          % (stats_tot["identified_by_text"], stats_tot["identified_by_stamp"],
             "every rollout, --key index" if key_mode == "index" else "where the sentence is shared within the chunk",
             len(overrides)))
    for o in overrides:
        print("  text overrides stamp:", o)
    print("keys (mode %s): per suite and arm, both models together: rollouts by key source; rollouts whose "
          "sentence names more than one instance of the chunk; instances per model sharing an original "
          "sentence within their chunk" % key_mode)
    for s in suites:
        for c in CONDS:
            agg = Counter()
            for lab in LABELS:
                agg.update(stats[(lab, s, c)])
            print("  %-15s %-9s %s | collides %d | sharing instances %d" % (
                s, c, ", ".join("%s %d" % (k[5:], v) for k, v in sorted(agg.items()) if k.startswith("key: ")),
                agg["key collides within chunk"], agg["instances sharing an original sentence"] // len(LABELS)))
    for c in consequential:
        print("  unsettled tie: %s %s %s stamp %s instance %d: folded %s, runner-up link would give %s" % (
            c[0] + (c[2], c[3], c[4], c[5])))
    print("checks passed: the records reproduce every OFT column on disk (position fold before a refold, "
          "identity fold after); every linked outcome == its EVAL file; every rollout's recorded sentence "
          "matches its instance; no EVAL outcome is missing from a log")
    print("\n%-12s %-15s %-9s %7s %7s %7s %7s %7s" % ("label", "suite", "arm", "old_n", "new_n", "moved", "added", "near-tie"))
    changes = []
    for lab in LABELS:
        for s in suites:
            for c in CONDS:
                key = (lab, s, c)
                o, nw = pos[key], new[key]
                moved = sorted(i for i in set(o) & set(nw) if o[i] != nw[i])
                added = sorted(set(nw) - set(o))
                lost = sorted(set(o) - set(nw))
                assert not lost, "the identity fold lost outcomes the position fold had: %s" % lost[:5]
                print("%-12s %-15s %-9s %7d %7d %7d %7d %7d  %s%s" % (
                    lab, s, c, len(o), len(nw), len(moved), len(added), stats[key]["near_tie_links"],
                    ("moved " + ",".join(map(str, moved)) + " ") if moved else "",
                    ("added " + ",".join(map(str, added))) if added else ""))
                changes += [(lab, s, c, i, o.get(i), nw[i]) for i in moved + added]

    # paired counts under both folds
    def paired(fold_, lab, s):
        S, R = fold_[(lab, s, "shipped")], fold_[(lab, s, "repaired")]
        ids = sorted(set(S) & set(R))
        return dict(n=len(ids), shipped=sum(S[i] for i in ids), repaired=sum(R[i] for i in ids),
                    gained=sum(1 for i in ids if R[i] and not S[i]), lost=sum(1 for i in ids if S[i] and not R[i]))

    print("\n%-12s %-15s %s" % ("label", "suite", "paired n / orig / repaired / gained / lost / delta_pp : position fold -> identity fold"))
    summary = {}
    for lab in LABELS:
        for s in suites:
            a, b = paired(pos, lab, s), paired(new, lab, s)
            summary[(lab, s)] = b
            f = lambda x: ("%d/%d/%d/%d/%d/%+.3f" % (x["n"], x["shipped"], x["repaired"], x["gained"], x["lost"],
                                                    100.0 * (x["gained"] - x["lost"]) / x["n"])) if x["n"] else "no paired instance"
            print("%-12s %-15s %s -> %s" % (lab, s, f(a), f(b)))

    # repeat agreement: every pair of processes that produced an outcome for the same instance
    print("\nrepeat agreement (pairs of processes with an outcome for the same instance and condition)")
    agree = {}
    for s in suites:
        pairs = dis = ppairs = pdis = 0
        for lab in LABELS:
            for c in CONDS:
                for v in ident[(lab, s, c)].values():
                    o = [x[2] for x in sorted(v)]
                    pairs += len(o) * (len(o) - 1) // 2
                    dis += sum(1 for x in range(len(o)) for y in range(x + 1, len(o)) if o[x] != o[y])
                for v in pos_all[(lab, s, c)].values():
                    ppairs += len(v) * (len(v) - 1) // 2
                    pdis += sum(1 for x in range(len(v)) for y in range(x + 1, len(v)) if v[x] != v[y])
        agree[s] = (dis, pairs)
        print("  %-15s identity %d/%d (%.2f%%)   position reader %d/%d (%.2f%%)" % (
            s, dis, pairs, 100.0 * dis / pairs if pairs else 0.0, pdis, ppairs, 100.0 * pdis / ppairs if ppairs else 0.0))

    if consequential:
        raise SystemExit("a near tie that the text does not settle could change a folded outcome; nothing written")
    if not write:
        print("\n(dry run: nothing written; pass --write to update the tables)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. the four OFT columns of the per-instance tables (added when absent)
    for s in suites:
        path = tables_dir / ("eval_table_libero_plus_%s.csv" % s)
        eol = "\r\n" if b"\r\n" in path.read_bytes() else "\n"
        rows = tables[s]
        cols = list(rows[0].keys())
        for lab in LABELS:
            for c in CONDS:
                if lab + COL[c] not in cols:
                    cols.append(lab + COL[c])
        for r in rows:
            i = int(r["instance"])
            for lab in LABELS:
                for c in CONDS:
                    v = new[(lab, s, c)].get(i)
                    r[lab + COL[c]] = "" if v is None else str(v)
        buf = io.StringIO()
        wr = csv.DictWriter(buf, fieldnames=cols, lineterminator=eol)
        wr.writeheader()
        wr.writerows(rows)
        with open(path, "w", newline="") as fh:
            fh.write(buf.getvalue())

    # 2. the OFT paired counts, first record by process start
    with (out_dir / "oft_paired_counts.csv").open("w", newline="") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["policy", "suite", "n", "shipped_successes", "repaired_successes", "gained", "lost",
                     "shipped_pct", "repaired_pct", "delta_pp", "rule"])
        for lab in LABELS:
            for s in suites:
                b = summary[(lab, s)]
                if not b["n"]:
                    continue
                wr.writerow([lab, s, b["n"], b["shipped"], b["repaired"], b["gained"], b["lost"],
                             "%.6f" % (100.0 * b["shipped"] / b["n"]), "%.6f" % (100.0 * b["repaired"] / b["n"]),
                             "%.6f" % (100.0 * (b["gained"] - b["lost"]) / b["n"]), "first_record_by_process_start"])

    # 3. the derived per-instance table, with the process each outcome came from
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator="\n")
    wr.writerow(["label", "suite", "condition", "instance", "outcome", "process_stamp", "rollout_index",
                 "chunk", "processes_with_outcome", "position_fold_outcome"])
    for lab in LABELS:
        for s in suites:
            for c in CONDS:
                key = (lab, s, c)
                for i in sorted(chosen[key]):
                    t, k, o, ch = chosen[key][i]
                    wr.writerow([lab, s, c, i, o, t, k, ch, len(ident[key][i]),
                                 "" if i not in pos[key] else pos[key][i]])
    with gzip.GzipFile(out_dir / "per_instance.csv.gz", "wb", mtime=0) as fh:
        fh.write(buf.getvalue().encode())
    print("\nwrote the OFT columns of %s/eval_table_libero_plus_<suite>.csv, %s/oft_paired_counts.csv and "
          "%s/per_instance.csv.gz" % (tables_dir, out_dir, out_dir))


def main():
    work = os.environ.get("WORK_ROOT")
    results = os.path.join(work, "results") if work else None
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="raw logs and EVAL files under --root -> events.tsv.gz and MANIFEST.sha256 under --out-dir")
    e.add_argument("--root", default=work, required=not work, help="the run directory (default: $WORK_ROOT)")
    e.add_argument("--out-dir", default=os.path.join(results, "oft_logs") if results else None, required=not results,
                   help="where the event stream goes (default: $WORK_ROOT/results/oft_logs)")
    f = sub.add_parser("fold", help="check the records and, with --write, fold them into the tables")
    f.add_argument("--events-dir", default=os.path.join(results, "oft_logs") if results else None, required=not results,
                   help="directory holding events.tsv.gz (default: $WORK_ROOT/results/oft_logs)")
    f.add_argument("--tables-dir", default=results, required=not results,
                   help="directory holding eval_table_libero_plus_<suite>.csv (default: $WORK_ROOT/results)")
    f.add_argument("--labels-dir", default=results, required=not results,
                   help="directory holding labels_<suite>.csv (default: $WORK_ROOT/results)")
    f.add_argument("--out-dir", default=results, required=not results,
                   help="where oft_paired_counts.csv and per_instance.csv.gz go (default: $WORK_ROOT/results)")
    f.add_argument("--write", action="store_true")
    f.add_argument("--key", choices=("text", "index"), default="text",
                   help="text: the original sentence, with the variant index where it collides (default); "
                        "index: the variant index from the OFT_RANGE line for every rollout, text as a check")
    a = ap.parse_args()
    if a.cmd == "extract":
        extract_to_dir(a.root, a.out_dir)
    else:
        fold(a.events_dir, a.tables_dir, a.labels_dir, a.out_dir, a.write, a.key)


if __name__ == "__main__":
    main()
