"""fold/refold_oft_logs.py end to end on a synthetic run directory: extract writes the event stream
and the manifest, fold checks them and adds the OFT columns to a table that does not have them."""
import csv
import gzip
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REFOLD = os.path.join(REPO_ROOT, "experiments", "liberoplus", "fold", "refold_oft_logs.py")

ORIG = ["pick up the alphabet soup and place it in the basket view 1 2 3",
        "pick up the alphabet soup and place it in the basket light 2"]
BASE = "pick up the alphabet soup and place it in the basket"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


def process_log(first, last, repair, stamp_t, stamp_b, eval_dir, tasks, outcomes, originals=None):
    """The lines one evaluator process appends to its chunk log."""
    lines = ["OFT_RANGE first=%d last=%d repair=%s" % (first, last, repair),
             "Created backup of original config at: /ckpt/config.json.back.%s" % stamp_b,
             "Logging to local log file: %s/EVAL-libero_object-openvla-%s.txt" % (eval_dir, stamp_t)]
    for k, (task, ok) in enumerate(zip(tasks, outcomes)):
        if originals:
            lines.append("INSTRUCTION_REPAIRED %r -> %r" % (originals[k], task))
        lines.append("Task: %s" % task)
        lines.append("Saved rollout MP4 at path: rollouts/2026_09_14/%s--openvla_oft--episode=%d--success=%s--task=x.mp4"
                     % (stamp_t, k, ok))
        lines.append("Success: %s" % ok)
    return "\n".join(lines) + "\n"


def eval_file(tasks, outcomes):
    return "".join("\nTask: %s\nSuccess: %s\n" % (t, o) for t, o in zip(tasks, outcomes))


def build(root):
    root = str(root)
    logs = os.path.join(root, "outputs", "logs")
    plus = os.path.join(root, "results", "eval_oft", "plus", "libero_object", "oft")
    # original condition: one process, instances 0 and 1
    d = os.path.join(plus, "shipped", "chunk_0_1")
    write(os.path.join(logs, "oftp_oft_plus_libero_object_shipped_0_1.log"),
          process_log(0, 1, False, "2026_09_14-04_08_47", "20260914_040848", d, ORIG, ["True", "False"]))
    write(os.path.join(d, "EVAL-libero_object-openvla-2026_09_14-04_08_47.txt"), eval_file(ORIG, ["True", "False"]))
    # repaired condition: the same chunk run twice, one after the other; the earlier process wins
    d = os.path.join(plus, "repaired", "chunk_0_1")
    write(os.path.join(logs, "oftp_oft_plus_libero_object_repaired_0_1.log"),
          process_log(0, 1, True, "2026_09_14-05_00_00", "20260914_050001", d, [BASE, BASE], ["True", "True"], ORIG)
          + process_log(0, 1, True, "2026_09_14-06_00_00", "20260914_060001", d, [BASE, BASE], ["False", "True"], ORIG))
    write(os.path.join(d, "EVAL-libero_object-openvla-2026_09_14-05_00_00.txt"), eval_file([BASE, BASE], ["True", "True"]))
    write(os.path.join(d, "EVAL-libero_object-openvla-2026_09_14-06_00_00.txt"), eval_file([BASE, BASE], ["False", "True"]))
    # labels and a table without OFT columns
    res = os.path.join(root, "results")
    with open(os.path.join(res, "labels_libero_object.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "task", "factor", "bddl", "instruction_polluted", "language"])
        w.writerow([0, "pick_up_the_alphabet_soup_and_place_it_in_the_basket", "view+initstate", "x_view_1.bddl", 1, ORIG[0]])
        w.writerow([1, "pick_up_the_alphabet_soup_and_place_it_in_the_basket", "light", "x_light_2.bddl", 1, ORIG[1]])
    with open(os.path.join(res, "eval_table_libero_plus_libero_object.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "pi0", "pi0_cleanlang"])
        w.writerow([0, 1, 1])
        w.writerow([1, 0, 1])
    return res


def run(*args):
    return subprocess.run([sys.executable, REFOLD] + list(args), capture_output=True, text=True)


def test_extract_then_fold(tmp_path):
    res = build(tmp_path)
    events = os.path.join(res, "oft_logs")
    r = run("extract", "--root", str(tmp_path), "--out-dir", events)
    assert r.returncode == 0, r.stderr
    assert os.path.isfile(os.path.join(events, "events.tsv.gz"))
    manifest = open(os.path.join(events, "MANIFEST.sha256")).read()
    assert "oftp_oft_plus_libero_object_shipped_0_1.log" in manifest and "oftp_oft_plus_libero_object_repaired_0_1.log" in manifest
    kinds = [l.split("\t")[0] for l in gzip.open(os.path.join(events, "events.tsv.gz"), "rt")]
    assert kinds.count("L") == 2 and kinds.count("E") == 3 and kinds.count("I") == 4 and kinds.count("G") == 3

    # dry run: columns absent, nothing written
    r = run("fold", "--events-dir", events, "--tables-dir", res, "--labels-dir", res, "--out-dir", res)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "columns absent (fresh fold) 4" in r.stdout
    assert "printed original 4" in r.stdout          # the repaired rollouts were keyed by the printed original
    assert "oft          libero_object   2/1/2/1/0/+50.000 -> 2/1/2/1/0/+50.000" in r.stdout
    assert "identity 1/2" in r.stdout                # one repeated instance disagrees between the two processes
    assert not os.path.exists(os.path.join(res, "oft_paired_counts.csv"))

    r = run("fold", "--events-dir", events, "--tables-dir", res, "--labels-dir", res, "--out-dir", res, "--write")
    assert r.returncode == 0, r.stderr + r.stdout
    rows = list(csv.DictReader(open(os.path.join(res, "eval_table_libero_plus_libero_object.csv"))))
    assert rows[0].keys() >= {"oft", "oft_cleanlang", "oftplus_sii", "oftplus_sii_cleanlang"}
    assert [r_["oft"] for r_ in rows] == ["1", "0"]
    assert [r_["oft_cleanlang"] for r_ in rows] == ["1", "1"]   # first process by start time, not the later rerun
    assert [r_["oftplus_sii"] for r_ in rows] == ["", ""]
    pc = list(csv.DictReader(open(os.path.join(res, "oft_paired_counts.csv"))))
    assert [(x["policy"], x["n"], x["shipped_successes"], x["repaired_successes"], x["gained"], x["lost"]) for x in pc] \
        == [("oft", "2", "1", "2", "1", "0")]
    assert os.path.isfile(os.path.join(res, "per_instance.csv.gz"))

    # a second fold sees its own result on disk
    r = run("fold", "--events-dir", events, "--tables-dir", res, "--labels-dir", res, "--out-dir", res)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "both folds agree 4" in r.stdout
