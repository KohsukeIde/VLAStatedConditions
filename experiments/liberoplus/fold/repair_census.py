"""Census of the instruction-repair defect.

    python3 repair_census.py --labels-dir $WORK_ROOT/results

The repair regex cuts at the first occurrence of an encoding keyword (view, initstate, noise, level,
sample, table, tb, light, add, language) anywhere in the instruction. Those words also occur in
ordinary task language ("from table center", "add the cream cheese"), so a regex-only repair gives
a truncated sentence for some instances. This counts them per suite and factor from
labels_<suite>.csv (columns: instance, task, factor, bddl, instruction_polluted, language), using the
regex alone; the evaluation's repair (eval/eval_clean_instruction.py) leaves the rewritten-language
family untouched, and the census shows how many instances that exception covers.
"""
import argparse, csv, collections, os, re

ENCODING_HEAD = re.compile(r"\s+(view|initstate|noise|level\d+|sample\d+|table|tb|light|add|language)\b.*$", re.IGNORECASE)  # verbatim from eval_clean_instruction.py
def clean(text):
    return ENCODING_HEAD.sub("", text).strip()

SUITES = ["libero_object", "libero_spatial", "libero_goal", "libero_10"]


def census(labels_dir):
    grand = collections.Counter(); total = 0
    for suite in SUITES:
        rows = list(csv.DictReader(open(os.path.join(labels_dir, "labels_%s.csv" % suite))))
        n = len(rows); bad = collections.Counter(); examples = {}
        kinds = collections.Counter()
        for r in rows:
            shipped = r["language"]; fixed = clean(shipped); factor = r["factor"]
            base = r["task"].replace("_", " ")
            is_lang = "language" in factor
            if is_lang:
                # a rewritten instruction must pass through unchanged (nothing filename-derived to remove)
                ok = (fixed == shipped)
                kind = "language variant truncated"
            else:
                ok = (fixed == base)
                kind = "base sentence truncated" if fixed != base and not fixed.startswith(base) else "encoding left behind"
            if not ok:
                bad[factor] += 1; kinds[kind] += 1
                examples.setdefault(kind, (shipped, fixed))
        affected = sum(bad.values())
        print("%s: %d instances, %d affected (%.1f%%)" % (suite, n, affected, 100.0 * affected / n))
        for k, v in kinds.most_common():
            print("   %-28s %5d   e.g. %r -> %r" % (k, v, examples[k][0][:90], examples[k][1][:60]))
        for f, v in bad.most_common():
            print("   factor %-28s %5d" % (f, v))
        grand[suite] = affected; total += n
    print("TOTAL affected:", sum(grand.values()), "of", "{:,}".format(total))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    work = os.environ.get("WORK_ROOT")
    ap.add_argument("--labels-dir", default=os.path.join(work, "results") if work else None, required=not work,
                    help="directory holding labels_<suite>.csv (default: $WORK_ROOT/results)")
    census(ap.parse_args().labels_dir)


if __name__ == "__main__":
    main()
