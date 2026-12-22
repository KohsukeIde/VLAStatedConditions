"""Synthetic contract tests for build_goal_instruction.py; all CLI outputs go under pytest's tmp_path."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "experiments/goal_instruction/build_goal_instruction.py"
SPEC = importlib.util.spec_from_file_location("goal_instruction_builder", SCRIPT)
gi = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gi)


def episode(task=0, state=0, success=False, steps=300, hits=None, starts=()):
    hits = hits or {}
    return {"task": task, "state": state, "success": success, "steps": steps,
            "counter_before_pin": state, "start": "".join("1" if k in starts else "0" for k in range(10)),
            "hit": "".join("1" if k in hits else "0" for k in range(10)),
            "first_hit": [hits.get(k) for k in range(10)], "task_seen_by_preprocessor": "instruction"}


def row(policy="pi0", condition="orig", successes=250, clean=50.0):
    episodes = [episode(t, s, success=(50 * t + s < successes)) for t in range(10) for s in range(50)]
    if condition == "empty":
        for e in episodes:
            e["task_seen_by_preprocessor"] = ""
    return {"policy": policy, "suite": "libero_goal", "condition": condition,
            "condition_id": "C%d" % gi.CONDITIONS.index(condition), "n": 500, "tasks": 10,
            "successes": successes, "success_pct": successes / 5, "clean_pct": clean,
            "delta_pp": None if condition == "orig" or clean is None else round(successes / 5 - clean, 1),
            "instructions": {str(t): "" if condition == "empty" else "instruction" for t in range(10)},
            "arm": "goalinstr_" + condition, "episodes": episodes}


def rejection(policy="pi0"):
    return {"policy": policy, "condition": "empty", "arm": "goalinstr_empty",
            "reason": "reproducible C4 processor rejection",
            "evidence": [{"task": 0, "log": "/cluster/example.log", "condition": "empty",
                          "instruction": "", "reproduced": True, "stage": "preprocessor",
                          "error": "ValueError: empty instruction text"}]}


def report(rows=None, incomplete=None, not_measurable=None):
    return {"rows": rows or [], "incomplete": incomplete or [], "not_measurable": not_measurable or []}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def cli(root, *args):
    """Run the builder with --out-dir root; outputs land directly in root."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", str(SCRIPT), *map(str, args), "--out-dir", str(root)],
                          env=env, cwd=root, text=True, capture_output=True)


def stat(value, low=None, high=None):
    return {"estimate": value, "ci95": [value if low is None else low, value if high is None else high]}


def test_wilson():
    assert gi.wilson(0, 10) == pytest.approx([0, 27.7532799863])
    assert gi.wilson(10, 10) == pytest.approx([72.2467200137, 100])
    assert gi.wilson(5, 10) == pytest.approx([23.6593090513, 76.3406909487])
    assert gi.rate([False, True])["estimate"] == 50
    with pytest.raises(ValueError):
        gi.wilson(0, 0)


def test_bootstrap_is_paired_stratified_and_reproducible():
    units = [(0, 0), (0, 1), (7, 0), (7, 1)]
    indices = gi.bootstrap_indices(units)
    assert indices.shape == (10000, 4)
    np.testing.assert_array_equal(indices, gi.bootstrap_indices(units))
    # The explicit shape/order verifies the shared default_rng draw, not just its seed.
    local = np.random.default_rng(20260924).integers(0, 2, size=(10000, 2, 2))
    expected = (local + np.array([0, 2])[None, :, None]).reshape(10000, 4)
    np.testing.assert_array_equal(indices, expected)
    assert np.all(indices[:, :2] < 2)
    assert np.all(indices[:, 2:] >= 2)
    before = np.array([0.0, 0.5, 0.0, 0.5])
    after = before + 0.25
    assert gi.contrast(after - before, indices) == stat(25)
    # Task-specific constant effects must also be degenerate: tasks are NOT resampled.
    assert gi.contrast([0, 0, 1, 1], indices) == stat(50)
    effects = np.array([-1, 0, 1, 0])
    expected_ci = np.percentile(100 * effects[expected].mean(axis=1), [2.5, 97.5])
    assert gi.contrast(effects, indices)["ci95"] == pytest.approx(expected_ci)


def test_window_specificity_true_at_start_and_censoring():
    control = [episode(state=0, steps=3), episode(state=1, steps=10),
               episode(state=2, steps=10), episode(state=3, steps=8, hits={1: 6})]
    wrong = [episode(state=0, steps=8, hits={1: 4}),
             episode(state=1, steps=10, hits={1: 10, 2: 5}),
             episode(state=2, steps=10, hits={0: 1, 1: 1}, starts=(0, 1)),
             episode(state=3, steps=5, hits={1: 5})]
    values = gi.redirection_units(list(reversed(control)), wrong)
    np.testing.assert_array_equal(values["window"], [3, 10, 10, 5])
    np.testing.assert_array_equal(values["G"], [0, 1, 0, 1])
    np.testing.assert_array_equal(values["S"], [0, 0.875, 0, 1])
    np.testing.assert_array_equal(values["F"], [1, 1, 0, 1])
    np.testing.assert_array_equal(values["D"], [1, 1, 0, 1])
    assert values["G"].mean() == 0.5  # start-true unit is retained in the denominator
    assert gi.completion(wrong[1], 1, 10)  # first_hit == W is included
    assert not gi.completion(wrong[1], 1, 9)
    description = gi.episode_descriptions(wrong)
    assert description["true_at_start"]["any"] == 1
    assert description["true_at_start"]["per_goal"][:2] == [1, 1]
    assert description["completed_goals"]["per_goal"][1]["estimate"] == 75
    assert sum(description["completed_goals"]["count_histogram"]) == 4
    assert sum(description["completed_goals"]["mask_counts"].values()) == 4


def test_incidental_gain_other_goals_and_wraparound():
    control = [episode(task=9, hits={0: 1, 1: 1, 2: 1})]
    wrong = [episode(task=9, hits={9: 1})]
    values = gi.redirection_units(control, wrong)
    assert values["G"].tolist() == [-1]
    assert values["S"].tolist() == [-0.75]  # excludes original goal 9; eight alternatives
    with pytest.raises(ValueError, match="unmatched"):
        gi.redirection_units(control, [episode(task=8)])


def test_d_uses_completion_on_both_sides():
    wrong = [episode(state=0, success=True, hits={0: 1, 1: 1}, starts=(0,)),
             episode(state=1, success=False, hits={0: 1, 1: 1}, starts=(1,)),
             episode(state=2, success=True, hits={0: 1, 1: 1}, starts=(0, 1)),
             episode(state=3, success=False, hits={0: 1, 1: 1})]
    values = gi.redirection_units([episode(state=s) for s in range(4)], wrong)
    np.testing.assert_array_equal(values["D"], [1, -1, 0, 0])


@pytest.mark.parametrize("c0,two,eight,label,reason", [
    (20, stat(-10, -15, -0.01), stat(0), "B+", "breaks"),
    (19.9, stat(0), stat(-10, -20, -1), "B+", "breaks"),
    (50, stat(-9.999, -15, -1), stat(0), "B?", "margin"),
    (50, stat(-10, -20, 0), stat(0), "B?", "margin"),
    (20, stat(0, -9.999, 9.999), stat(0), "B0", "within"),
    (19.999, stat(0), stat(0), "B?", "floor-limited"),
    (20, stat(0, -10, 1), stat(0), "B?", "margin"),
    (20, stat(0), stat(0, -1, 10), "B?", "margin"),
    (50, stat(10, 1, 15), stat(0), "B?", "increase"),
    (10, stat(10, 1, 15), stat(0), "B?", "floor-limited"),
    (50, stat(0), None, "B?", "incomplete"),
    (50, stat(-10, -12, -1), None, "B+", "breaks"),
    (None, None, None, "B?", "incomplete"),
])
def test_b_boundaries(c0, two, eight, label, reason):
    actual = gi.classify_b(c0, two, eight)
    assert actual["category"] == label
    assert reason in actual["reason"]


@pytest.mark.parametrize("delta,gain,specificity,label,reason", [
    (stat(-10, -20, -0.01), stat(1, 0.01, 2), stat(1, 0.01, 2), "A+", "targeted"),
    (stat(-9.999, -15, -1), stat(2), stat(2), "A?", "loss below the 10-point threshold"),
    (stat(-10, -20, 0), stat(2), stat(2), "A?", "loss interval does not exclude zero"),
    (stat(-10), stat(1, 0, 2), stat(2), "A?", "disrupted without shown redirection"),
    (stat(-10), stat(2), stat(1, 0, 2), "A?", "disrupted without shown redirection"),
    (stat(-10), stat(0), stat(2), "A?", "disrupted without shown redirection"),
    (stat(-10), stat(2), stat(0), "A?", "disrupted without shown redirection"),
    (stat(-10), stat(-2, -3, -1), stat(2), "A?", "disrupted without shown redirection"),
    (stat(-10), stat(2), stat(-2, -3, -1), "A?", "disrupted without shown redirection"),
    (None, None, None, "A?", "incomplete"),
])
def test_a_boundaries(delta, gain, specificity, label, reason):
    actual = gi.classify_a(delta, gain, specificity)
    assert actual["category"] == label
    assert reason in actual["reason"]
    if reason in ("disrupted without shown redirection", "loss below the 10-point threshold"):
        assert actual["sublabel"] == reason


@pytest.mark.parametrize("interval,expected", [([-1, 0], False), ([0, 1], False),
                                            ([-1, 1], False), ([-2, -1], True), ([1, 2], True)])
def test_excludes_zero_is_strict(interval, expected):
    assert gi.excludes_zero({"ci95": interval}) is expected


def test_import_refusal_preserves_existing_file_and_partial_omits(tmp_path):
    source = tmp_path / "aggregate.json"
    incomplete = {"policy": "pi0", "condition": "sfx2", "arm": "goalinstr_sfx2", "errors": ["task 4 missing"]}
    write_json(source, report([row()], [incomplete]))
    out = tmp_path / "goal_instruction.json"
    refused = cli(tmp_path, "--import", source)
    assert refused.returncode != 0
    assert not out.exists()
    assert not (tmp_path / "goal_instruction_analysis.json").exists()
    out.write_text("existing file\n")
    refused = cli(tmp_path, "--import", source)
    assert refused.returncode != 0
    assert out.read_text() == "existing file\n"
    assert "39 of 40" in refused.stderr
    allowed = cli(tmp_path, "--import", source, "--allow-partial")
    assert allowed.returncode == 0, allowed.stderr
    assert "pi0/sfx2: task 4 missing" in allowed.stderr
    imported = json.loads(out.read_text())
    assert len(imported) == 1 and imported[0]["condition"] == "orig"
    assert imported[0]["calibration_pct"] is None
    assert imported[0]["episodes"] == row()["episodes"]


def test_full_roster_import_calibration_rejection_and_schema(tmp_path):
    rows = [row(p, c) for p in gi.SHOW for c in gi.CONDITIONS if (p, c) != ("pi0", "empty")]
    source = tmp_path / "aggregate.json"
    write_json(source, report(rows, not_measurable=[rejection()]))
    calibration = tmp_path / "calibration.json"
    write_json(calibration, [
        {"policy": "pi0", "suite": "libero_object", "condition": "released", "success_pct": 99},
        {"policy": "pi0", "suite": "libero_goal", "condition": "other", "success_pct": 98},
        {"policy": "pi0", "suite": "libero_goal", "condition": "released", "success_pct": 79.8}])
    result = cli(tmp_path, "--import", source, "--calibration", calibration)
    assert result.returncode == 0, result.stderr
    imported = json.loads((tmp_path / "goal_instruction.json").read_text())
    assert len(imported) == 40
    for r in imported:
        assert r["calibration_pct"] == (79.8 if r["policy"] == "pi0" else None)
        if "not_measurable" in r:
            assert r["not_measurable"] == "ValueError: empty instruction text"
            assert "episodes" not in r
        else:
            assert set(r) == gi.ROW_FIELDS | {"calibration_pct"}
    assert not (tmp_path / "goal_instruction_analysis.json").exists()  # import and build are separate operations
    built = cli(tmp_path)
    assert built.returncode == 0, built.stderr
    analysis = json.loads((tmp_path / "goal_instruction_analysis.json").read_text())
    assert len(analysis["models"]) == 8 and analysis["missing_arms"] == []
    assert analysis["groups"]["A?/B0"]["count"] == 8
    assert all(analysis["groups"][a + "/" + b]["count"] == 0
               for a in ("A+", "A?") for b in ("B+", "B0", "B?") if (a, b) != ("A?", "B0"))
    macros = (tmp_path / "goal_instruction_numbers.tex").read_text()
    names = re.findall(r"\\newcommand\{\\([^}]+)\}", macros)
    assert len(names) == len(set(names))
    assert all(re.fullmatch(r"Goal[A-Za-z]+", n) for n in names)


@pytest.mark.parametrize("corruption", ["n", "tasks", "duplicate", "task", "state", "successes", "success_pct",
                                       "clean_pct", "delta_pp", "first_zero", "first_late", "first_missing",
                                       "first_without_hit", "steps", "start", "condition_id"])
def test_invalid_claimed_complete_arm_refused_even_in_partial_mode(tmp_path, corruption):
    rows = [row(), row(condition="sfx2", successes=200)]
    bad = rows[1]
    if corruption in ("n", "tasks", "successes", "success_pct", "clean_pct", "delta_pp"):
        bad[corruption] += 1
    elif corruption == "duplicate":
        bad["episodes"][-1] = copy.deepcopy(bad["episodes"][0])
    elif corruption in ("task", "state"):
        bad["episodes"][0][corruption] = 50
    elif corruption.startswith("first_"):
        bad["episodes"][0]["hit"] = "1000000000" if corruption != "first_without_hit" else "0000000000"
        bad["episodes"][0]["first_hit"][0] = {"first_zero": 0, "first_late": 301,
                                             "first_missing": None, "first_without_hit": 1}[corruption]
    elif corruption == "steps":
        bad["episodes"][0]["steps"] = 301
    elif corruption == "start":
        bad["episodes"][0]["start"] = "not bits"
    elif corruption == "condition_id":
        bad["condition_id"] = "C2"
    source = tmp_path / "aggregate.json"
    write_json(source, report(rows))
    result = cli(tmp_path, "--import", source, "--allow-partial")
    assert result.returncode != 0
    assert not (tmp_path / "goal_instruction.json").exists()


def test_missing_control_preserves_arm_without_inventing_delta(capsys):
    rows = gi.import_report(report([row(condition="sfx2", clean=None)]), [], True)
    assert rows[0]["clean_pct"] is None and rows[0]["delta_pp"] is None
    assert "pi0/orig" in capsys.readouterr().err
    analysis = gi.analyse(rows)
    result = analysis["models"]["pi0"]
    assert result["deltas"]["sfx2"] is None
    assert result["A"]["category"] == "A?" and result["B"]["category"] == "B?"
    assert analysis["largest_suffix_loss"]["value"] is None


def test_duplicate_conflicting_and_nonempty_rejections():
    r = row()
    with pytest.raises(ValueError, match="duplicate"):
        gi.import_report(report([r, r]), [], True)
    inc = {"policy": "pi0", "condition": "orig", "arm": "goalinstr_orig", "errors": ["missing"]}
    with pytest.raises(ValueError, match="conflicting"):
        gi.import_report(report([r], [inc]), [], True)
    nm = rejection()
    nm.update(condition="wrong", arm="goalinstr_wrong")
    with pytest.raises(ValueError, match="C4-only"):
        gi.import_report(report(not_measurable=[nm]), [], True)


def test_build_outputs_table_macros_categories_and_bootstrap_sharing(tmp_path, monkeypatch):
    rows = [row(condition=c) for c in gi.CONDITIONS if c != "empty"]
    # A full wrong episode completes the target; original successes remain the route outcome.
    wrong = next(r for r in rows if r["condition"] == "wrong")
    for e in wrong["episodes"]:
        j = (e["task"] + 1) % 10
        e["hit"] = "".join("1" if k == j else "0" for k in range(10))
        e["first_hit"][j] = 1
    wrong["episodes"][0]["start"] = "0100000000"
    imported = gi.import_report(report(rows, not_measurable=[rejection()]), [], True)
    write_json(tmp_path / "goal_instruction.json", imported)
    calls = []
    original = gi.contrast

    def record_contrast(values, indices):
        calls.append(indices)
        return original(values, indices)

    monkeypatch.setattr(gi, "contrast", record_contrast)
    analysis = gi.analyse(imported)
    assert len(calls) == 6  # three deltas, G, S, descriptive D
    assert all(indices is calls[0] for indices in calls)
    m = analysis["models"]["pi0"]
    assert m["F"]["estimate"] == 99.8
    assert m["G"]["estimate"] == 99.8
    assert m["true_at_start_any"] == analysis["true_at_start_any"] == 1
    assert len(m["per_task"]) == 10
    assert all(set(v) == set(gi.CONDITIONS) for v in m["per_task"].values())
    assert m["per_task"]["0"]["orig"] == {"successes": 50, "n": 50, "success_pct": 100}
    assert m["per_task"]["0"]["empty"] is None
    assert m["empty_idealised_reference_pct"] == 5
    assert analysis["groups"]["A?/B0"]["count"] == 1
    assert analysis["bootstrap"]["replicates"] == 10000
    result = cli(tmp_path)
    assert result.returncode == 0, result.stderr
    saved = json.loads((tmp_path / "goal_instruction_analysis.json").read_text())
    assert saved == analysis
    table = (tmp_path / "goal_instruction.tex").read_text()
    assert table.startswith(gi.HEAD)
    assert r"\begin{tabular}{lrrrrrr}" in table and r"\begin{table}" not in table
    assert "50.0 (+0.0)" in table and "99.8 & n/m" in table
    assert "(-0.0)" not in table
    macros = (tmp_path / "goal_instruction_numbers.tex").read_text()
    names = re.findall(r"\\newcommand\{\\([^}]+)\}", macros)
    assert names and len(names) == len(set(names))
    assert all(re.fullmatch(r"Goal[A-Za-z]+", n) for n in names)
    for name in ("GoalPiZeroCZero", "GoalPiZeroSfxTwoDeltaCI", "GoalPiZeroGCI", "GoalPiZeroSCI",
                 "GoalPiZeroF", "GoalPiZeroD", "GoalAUnresolvedBZeroCount", "GoalPiZeroWrongTrueAtStart"):
        assert name in names
    assert "pi0 (A?, B0)" in result.stdout


def test_calibration_accepts_endpoint_rates_and_calibration_rows(tmp_path):
    e0 = tmp_path / "endpoint_rates.json"
    write_json(e0, [{"suite": "libero_goal", "policy": "pi0", "n": 500, "successes": 406, "success_pct": 81.2},
                    {"suite": "libero_goal", "policy": "pi0_h10", "n": 500, "successes": 423, "success_pct": 84.6},
                    {"suite": "libero_object", "policy": "pi0", "n": 500, "successes": 327, "success_pct": 65.4},
                    {"suite": "libero_goal", "policy": "xvla", "tasks": 0, "n": 0, "successes": 0, "success_pct": None,
                     "incomplete": "requires ten fully validated tasks and 500 episodes"}])
    assert gi.read_calibration(e0) == [{"policy": "pi0", "suite": "libero_goal", "condition": "released",
                                        "success_pct": 81.2}]
    rows = tmp_path / "calibration.json"
    write_json(rows, [{"policy": "pi0", "suite": "libero_goal", "condition": "h10", "success_pct": 84.6},
                      {"policy": "pi0", "suite": "libero_goal", "condition": "released", "success_pct": 81.2}])
    assert gi.read_calibration(rows) == gi.read_calibration(e0)
    imported = gi.import_report(report([row()]), gi.read_calibration(e0), True)
    assert imported[0]["calibration_pct"] == 81.2
    packed = tmp_path / "goal_instruction.json.gz"
    import gzip
    packed.write_bytes(gzip.compress(json.dumps(imported).encode()))
    result = cli(tmp_path, "--episodes", packed)
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "goal_instruction_analysis.json").read_text())["models"]["pi0"]["calibration_pct"] == 81.2


def test_order_names_largest_loss_and_negative_zero():
    rows = [row(p, c, successes=200 if c == "sfx2" else 250)
            for p in ("smolvla", "smolvla_plus") for c in gi.CONDITIONS]
    result = gi.analyse(rows)
    assert result["model_order"] == ["smolvla", "smolvla_plus"]
    assert result["largest_suffix_loss"] == {"value": 10, "policy": "smolvla", "k": 2}
    assert gi.joined_names(["SmolVLA+", "SmolVLA"]) == "SmolVLA+ and SmolVLA"
    assert gi.joined_names([]) == "none"
    assert gi.number(-0.0, True) == "+0.0"
    assert gi.number(-1e-12, True) == "+0.0"
    # A higher C0 precedes alphabetical display-name order.
    for r in rows:
        if r["policy"] == "smolvla_plus":
            r["clean_pct"] = 60.0
            if r["condition"] == "orig":
                r["episodes"] = row(successes=300)["episodes"]
                r["successes"], r["success_pct"] = 300, 60.0
            else:
                r["delta_pp"] = r["success_pct"] - 60
    assert gi.analyse(rows)["model_order"] == ["smolvla_plus", "smolvla"]
