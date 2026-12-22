#!/usr/bin/env python3
"""Appendix table app_adaptation: the 21 adaptation
contrasts as one row per (task, regime), grouped by task with \\multirow, base first then the seven
regimes in the record's own order.

Reads the same record scripts/build_appendix_b_adaptation.py reads: data/adaptation.json. That
script's own row-grouped-by-regime grid (tables/appendix_b_adaptation_grid.tex) and
scripts/build_assets.py's outputs (tables/adaptation_full.tex, tables/adaptation_main.tex) are
untouched. Its "Within" column gives the smaller band, 5 or 10 points, that holds the 90% interval of
the change in the standard score: the record's blind_regression_eps05 and blind_regression_eps10 flags,
which equal the band tests because every contrast has a resolved loss (see within5).

Regime labels are reworded from each arm's own "arm" field into "<which demonstrations>, <what is
trained>, <update budget>" (v2 spec item 7):
    n200_updates_full     "All 200, whole model, fixed steps"
    n200_updates_frozen   "All 200, backbone frozen, fixed steps"
    first50_updates_full  "First 50, whole model, fixed steps"
    rand50_updates_full   "Random 50, whole model, fixed steps"
    rand50_updates_frozen "Random 50, backbone frozen, fixed steps"
    rand50_epoch_full     "Random 50, whole model, fixed epochs"
    rand50_epoch_frozen   "Random 50, backbone frozen, fixed epochs"
"fixed steps" = fixed number of gradient updates regardless of dataset size ("updates" in the slug
and the arm field); "fixed epochs" = fixed number of passes per demonstration instead (the "epoch"
arms, scripts/fig_adaptation_scatter.py's own wording: "fixed passes per demonstration instead of
fixed updates"). "backbone frozen" = the vision-language backbone kept frozen (the "frozen" slugs);
"whole model" = the "full" slugs.

Writes tables/app_adaptation.tex.
"""
import json
from pathlib import Path

import apptbl_common as C

ROOT = Path(__import__("os").environ["REPRODUCE_OUT"])
TASKS = [0, 5, 8]
# One short word per column, so no cell wraps (a single "regime" column wrapped to three lines).
REGIMES = [
    ("n200_updates_full", ("All 200", "Whole model", "Fixed")),
    ("n200_updates_frozen", ("All 200", "Action expert", "Fixed")),
    ("first50_updates_full", ("First 50", "Whole model", "Fixed")),
    ("rand50_updates_full", ("Random 50", "Whole model", "Fixed")),
    ("rand50_updates_frozen", ("Random 50", "Action expert", "Fixed")),
    ("rand50_epoch_full", ("Random 50", "Whole model", "Scaled")),
    ("rand50_epoch_frozen", ("Random 50", "Action expert", "Scaled")),
]


def within5(r):
    """The record's own flag. Its rule (blindness_rule in source_snapshots/o1_corrected.json) is a
    loss in reference-selected success together with a 90% interval for the change in the standard
    score inside (-5, +5) points, evaluated before rounding: three intervals print as ending at +5.0,
    and recomputing the test from the rounded values in data/adaptation.json marked 9 or 6 rows where
    Section 4.1 counts 7. Every contrast here has the loss, so the flag is the +-5 test alone."""
    if not r["delta_field_ref_ci"][1] < 0:
        raise SystemExit("%s on task %d has no resolved loss; the flag no longer equals the +-5 test"
                         % (r["slug"], r["task"]))
    return r["blind_regression_eps05"]


def main():
    d = json.loads((ROOT / "data" / "adaptation.json").read_text())
    arms = {(r["task"], r["slug"]): r for r in d["arms"]}
    slugs = {s for _, s in arms}
    missing = sorted({s for s, _ in REGIMES} - slugs)
    if missing:
        raise SystemExit("regime slugs changed: missing %s" % missing)

    # The +-10 flag is the record's own blind_regression_eps10 (source_snapshots/o1_corrected.json, the
    # record data/adaptation.json was cut from), so both counts the main text gives can be read off the
    # table; the criteria are stated in this table's caption .
    o1 = json.loads((ROOT / "source_snapshots" / "o1_corrected.json").read_text())
    wide = {(r["task"], r["slug"]): r["blind_regression_eps10"] for r in o1["arms"]}
    lines = []
    for t in TASKS:
        b = arms[(t, "base")]
        # One italic row per task, as Table 10 groups its rows, instead of a Task column: the table
        # ran past the text width by 24pt with the column (2026-09-25).
        lines.append(r"\multicolumn{7}{l}{\textit{Task %d}} \\" % t)
        lines.append(" & ".join([
            r"\multicolumn{3}{l}{Base model}",
            C.pct(b["bench"]), C.pct(b["field_ref"]), "--", "",
        ]) + r" \\")
        for slug, label in REGIMES:
            r = arms[(t, slug)]
            lines.append(" & ".join([
                *label,
                C.pct(r["bench"]), C.pct(r["field_ref"]),
                C.valci(r["delta_field_ref"], *r["delta_field_ref_ci"]),
                "5\\,pp" if within5(r) else ("10\\,pp" if wide[(t, slug)] else "No"),
            ]) + r" \\")
        lines.append(r"\midrule")
    lines.pop()  # drop the trailing \midrule after the last task group
    yes = sum(within5(r) for (t, slug), r in arms.items() if slug != "base")
    damaged = d["summary"]["damaged_reference_field"]
    if damaged[0] == damaged[1] and yes != d["summary"]["blind_regression_eps05"][0]:
        raise SystemExit("Within 5 marks %d rows, the record counts %s" % (yes, d["summary"]["blind_regression_eps05"]))
    yes10 = sum(v for (t, slug), v in wide.items() if slug != "base" and t in TASKS)
    if yes10 != o1["summary"]["blind_regression_eps10"][0]:
        raise SystemExit("Within 10 marks %d rows, the record counts %s" % (yes10, o1["summary"]["blind_regression_eps10"]))

    header = ("% Generated by scripts/build_app_adaptation.py from data/adaptation.json "
               "(as scripts/build_appendix_b_adaptation.py).\n")
    table = "\n".join([
        r"\begin{tabular}{@{}lllrrlc@{}}",
        r"\toprule",
        r"Demonstrations & Trained part & Updates & Standard & Ref.-selected & Change & Within \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}"])
    (ROOT / "tables" / "app_adaptation.tex").write_text(header + table + "\n")
    print("wrote tables/app_adaptation.tex: %d tasks x 8 rows; regime labels: %s"
          % (len(TASKS), [", ".join(lab) for _, lab in REGIMES]))


if __name__ == "__main__":
    main()
