#!/usr/bin/env python3
"""Inspect the saved zero-update processors on matched recorded observations."""

import argparse
import copy
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import os
from pathlib import Path
import re
import tempfile

# CPU/login-node inspection must also find the cached tokenizer offline.
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCHDYNAMO_DISABLE"):
    os.environ[_key] = "1"

import numpy as np
import torch
from safetensors.torch import load_file

from check_rotation_output import (
    load_processors, postprocessor_probe, unnormalize, capture_preprocessor, observation_batch,
)
from make_basestats_dataset import sha256

PRE = "policy_preprocessor_step_2_normalizer_processor.safetensors"
POST = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
FILES = ("config.json", "model.safetensors", "policy_preprocessor.json", PRE,
         "policy_postprocessor.json", POST)
FEATURES = ("action", "observation.state")
STATS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")
SWEEP = (-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3)
OFF_CELLS = ((0.04, 0), (0.08, 0), (0.12, 0), (-0.08, 0), (0, -0.08))
FORWARD = "(tensor - mean) / (std + eps)"
INVERSE = "tensor * std + mean"
EPS = 1e-8


def require(condition, name):
    if not condition:
        raise ValueError(name)


def jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def normalizer(pipeline, post=False):
    word = "Unnormalizer" if post else "Normalizer"
    found = [step for step in pipeline.steps if word in type(step).__name__]
    require(len(found) == 1, f"expected one {word}, found {len(found)}")
    return found[0]


def tensor_stats(pipeline, post=False):
    return normalizer(pipeline, post)._tensor_stats


def stats_equal(left, right):
    return (set(left) == set(right) and all(
        set(left[f]) == set(right[f]) and all(torch.equal(left[f][s], right[f][s])
                                             for s in left[f]) for f in left))


def intended_stats(flat, features=FEATURES):
    return {f: {s: flat[f"{f}.{s}"] for s in STATS} for f in features}


def original(root, task, seed=1):
    return root / (f"outputs/train/pi05_vla_curated_n200_task{task}_ts{seed}/"
                   "checkpoints/last/pretrained_model")


def tokenizer_config(path):
    document = json.loads((path / "policy_preprocessor.json").read_text())
    steps = [s for s in document["steps"] if "tokenizer" in s["registry_name"]
             and "prepare_state" not in s["registry_name"]]
    require(len(steps) == 1, f"{path}: expected one tokenizer step")
    cfg = steps[0]["config"]
    # LeRobot 0.5.2 serializes TokenizerProcessorStep.tokenizer_name.
    require("tokenizer_name" in cfg and "max_length" in cfg, f"{path}: missing tokenizer config")
    return {"tokenizer_name": cfg["tokenizer_name"], "max_length": cfg["max_length"]}


def evaluation_config(path):
    cfg = json.loads((path / "config.json").read_text())
    names = ("type", "dtype", "chunk_size", "n_action_steps", "empty_cameras",
             "input_features", "output_features", "normalization_mapping")
    require(all(k in cfg for k in names), f"{path}: missing evaluation config fields")
    return {**{k: cfg[k] for k in names}, **tokenizer_config(path),
            "runner_overrides": {"n_action_steps": 5},
            "effective_n_action_steps": 5}


def files_read_by_eval():
    import lerobot

    package = Path(lerobot.__file__).parent
    needles = ("config.json", "model.safetensors", "train_config.json",
               "policy_preprocessor", "policy_postprocessor", ".safetensors")
    sources = ("scripts/lerobot_eval.py", "policies/factory.py", "policies/pretrained.py",
               "policies/pi05/modeling_pi05.py")
    return {"scope": "checkpoint-local assets and the separately recorded tokenizer dependency",
            "package": str(package), "literals": list(needles),
            "matching_lines": {f"lerobot/{name}": [
                {"line": i, "text": line, "matches": [n for n in needles if n in line]}
                for i, line in enumerate((package / name).read_text().splitlines(), 1)
                if any(n in line for n in needles)] for name in sources}}


def pipeline_record(pipeline, path, post=False):
    step = normalizer(pipeline, post)
    cfg = step.get_config() if hasattr(step, "get_config") else {
        k: getattr(step, k) for k in ("eps", "norm_map", "features")}
    name = "policy_postprocessor.json" if post else "policy_preprocessor.json"
    return {"step_classes": [type(s).__name__ for s in pipeline.steps],
            "registry_names": [s["registry_name"] for s in json.loads((path / name).read_text())["steps"]],
            "normalizer_config": jsonable(cfg),
            "tensor_stats": jsonable({f: {s: step._tensor_stats[f][s] for s in STATS} for f in FEATURES})}


_MODEL_HASH_CACHE = {}


def model_sha256(path, base):
    """sha256 of a directory's weights, hashing the 7.5 GB base file once and reusing it for hardlinks."""
    a, b = (path / "model.safetensors").stat(), (base / "model.safetensors").stat()
    key = (a.st_dev, a.st_ino)
    if key not in _MODEL_HASH_CACHE:
        _MODEL_HASH_CACHE[key] = sha256(path / "model.safetensors")
    return _MODEL_HASH_CACHE[key]


def identity(path, base):
    a, b = (path / "model.safetensors").stat(), (base / "model.safetensors").stat()
    return {"path": str(path.resolve()),
            "sha256": {n: (model_sha256(path, base) if n == "model.safetensors" else sha256(path / n)) for n in FILES},
            "model_inode": {"st_dev": a.st_dev, "st_ino": a.st_ino},
            "base_model_inode": {"st_dev": b.st_dev, "st_ino": b.st_ino},
            "model_inode_equals_base": (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino),
            "evaluation_config": evaluation_config(path)}


def sweep(post):
    rows = []
    for z in SWEEP:
        chunk = torch.zeros(1, 50, 7)
        chunk[..., 3:6] = z
        output = unnormalize(post, chunk)
        require(output.shape == chunk.shape and bool(torch.isfinite(output).all()), "invalid sweep output")
        rows.append({"z": z, "rotation": output[0, 0, 3:6].tolist(),
                     "all_rotation_exactly_zero": bool((output[..., 3:6] == 0).all())})
    return rows


def equal_value(a, b):
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(equal_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(equal_value(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return bool(np.array_equal(a, b))
    return bool(a == b)


def manifest(path):
    rows = [json.loads(line) for line in (path / "meta/rs_cells.jsonl").read_text().splitlines() if line.strip()]
    ids = [int(r["dataset_episode_index"]) for r in rows]
    require(len(set(ids)) == len(ids), f"{path}: duplicate manifest episode ids")
    return sorted(rows, key=lambda r: int(r["dataset_episode_index"]))


def episode_frames(ds):
    table = getattr(ds.meta, "episodes", None)
    if table is not None:
        # v3 metadata is a table; row episode_index is authoritative, never row position.
        if hasattr(table, "to_dict") and not hasattr(table, "column_names"):
            table = table.to_dict("records")
        rows = list(table.values()) if isinstance(table, dict) else list(table)
        if rows and all(isinstance(r, dict) and all(k in r for k in (
                "episode_index", "dataset_from_index", "dataset_to_index")) for r in rows):
            result = {}
            for row in rows:
                ep = int(row["episode_index"])
                require(ep not in result, f"duplicate metadata episode {ep}")
                result[ep] = list(range(int(row["dataset_from_index"]), int(row["dataset_to_index"])))
            return result
    # The episode column describes dataset indices, independent of init_index.
    result = {}
    for index, episode in enumerate(ds.hf_dataset["episode_index"]):
        result.setdefault(int(episode), []).append(index)
    return result


def frame_probe(pre, path, item):
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

    captured = capture_preprocessor(pre, path, item)
    state = np.asarray(captured["normalized_state"], dtype=np.float32).reshape(-1)
    require(state.shape == (8,), "normalized state must have 8 dimensions")
    require(len(captured["prompt"]) == 1, "expected one prompt")
    prompt = captured["prompt"][0]
    match = re.search(r", State:\s*([^;]+);\s*\nAction:", prompt)
    require(match is not None, "state bins not found in generated prompt")
    prompt_bins = [int(x) for x in match[1].split()]
    bins = (np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1).tolist()
    require(prompt_bins == bins, f"prompt bins differ: {prompt_bins} != {bins}")
    with torch.inference_mode():
        batch = pre(observation_batch(item))
    tokens, mask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    require(tokens.shape == mask.shape and tuple(tokens.shape) == (1, 200), "expected (1,200) tokens/mask")
    record = {"normalized_state": state.tolist(), "bins": bins, "prompt_bins": prompt_bins,
              "bins_agree": True, "prompt": prompt, "token_ids": tokens[0].tolist(),
              "attention_mask": mask[0].tolist(), "effective_tokens": tokens[mask.bool()].tolist(),
              "lower_overflow_dims": np.flatnonzero(state < -1).tolist(),
              "upper_overflow_dims": np.flatnonzero(state >= 1).tolist(),
              "endpoint_bin_dims": np.flatnonzero((state >= 127 / 128) & (state < 1)).tolist()}
    return record, copy.deepcopy(batch)


def summarize_frames(frames):
    groups = {}
    for frame in frames:
        groups.setdefault((frame["cell"], frame["frame_type"]), []).append(frame)
    summaries = []
    categories = ("lower_overflow_dims", "upper_overflow_dims", "endpoint_bin_dims")
    for (cell, kind), group in sorted(groups.items()):
        entry = {"cell": cell, "frame_type": kind, "frames": len(group), "processors": {}}
        for name in group[0]["processors"]:
            probes = [f["processors"][name] for f in group]
            entry["processors"][name] = {
                "mean_counts": {c: float(np.mean([len(p[c]) for p in probes])) for c in categories},
                "effective_tokens_differ_fraction": float(np.mean([p["effective_tokens_differ"] for p in probes]))}
        entry["orig_per_state_dim_fractions"] = {
            c: [float(np.mean([d in f["processors"]["orig"][c] for f in group])) for d in range(8)]
            for c in categories}
        summaries.append(entry)
    return summaries


def matched_observations(root, task, paths, loaded, n_standard, result):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    result.update(frames=[], selection={}, summaries=[],
                  note="Matched recorded observations, not reverified evaluator resets or rollout prevalence. "
                       "Midpoints are scripted-controller states and are summarized separately.")
    confined = True
    for kind in ("curated", "broad"):
        path = root / f"lerobot_data/libero_vla_genesis/{kind}_n200_task{task}"
        rows = manifest(path)
        if kind == "curated":
            by_state = {i: [r for r in rows if int(r["init_index"]) == i] for i in range(n_standard)}
            selected = [v[0] for v in by_state.values() if v]
            result["selection"][kind] = {
                "selected_episode_by_state": {str(i): int(v[0]["dataset_episode_index"]) for i, v in by_state.items() if v},
                "missing_states": [i for i, v in by_state.items() if not v],
                "duplicate_states": {str(i): [int(r["dataset_episode_index"]) for r in v]
                                     for i, v in by_state.items() if len(v) > 1}}
        else:
            selected = [r for r in rows if any(abs(float(r["dx"]) - x) <= 1e-9 and
                        abs(float(r["dy"]) - y) <= 1e-9 for x, y in OFF_CELLS)]
            result["selection"][kind] = {"selected_episodes": selected}
        ds = LeRobotDataset("local/libero-" + path.name.replace("_", "-"), root=path)
        frames_by_episode = episode_frames(ds)
        for row in selected:
            ep, saved = int(row["dataset_episode_index"]), int(row["saved_frames"])
            require(ep in frames_by_episode, f"{path}: missing episode {ep}")
            indices = frames_by_episode[ep]
            require(saved > 0 and len(indices) == saved, f"{path}: episode {ep} saved_frames mismatch")
            cell = next(((x, y) for x, y in ((0, 0),) + OFF_CELLS
                         if abs(float(row["dx"]) - x) <= 1e-9 and abs(float(row["dy"]) - y) <= 1e-9), None)
            require(cell is not None, f"unexpected selected cell: {row}")
            for frame_type, offset in (("initial", 0), ("midpoint", saved // 2)):
                index = indices[offset]
                item = ds[index]
                require(int(item["episode_index"]) == ep and int(item["frame_index"]) == offset,
                        f"{path}: frame identity mismatch episode={ep} offset={offset}")
                raw_task = copy.deepcopy(item["task"])
                frame = {"dataset": str(path), "dataset_episode_index": ep, "init_index": int(row["init_index"]),
                         "dataset_index": index, "frame_index": offset, "frame_type": frame_type,
                         "cell": f"{cell[0]:g},{cell[1]:g}", "raw_task": raw_task, "processors": {}}
                batches = {}
                for name, (_, pre, _) in loaded.items():
                    probe, batches[name] = frame_probe(pre, paths[name], item)
                    probe["raw_task_identical"] = equal_value(raw_task, item["task"])
                    require(probe["raw_task_identical"], f"{name}: raw task mutated")
                    frame["processors"][name] = probe
                base = frame["processors"]["base"]["effective_tokens"]
                allowed = {"observation.state", "observation.language.tokens", "observation.language.attention_mask", "task"}
                for name, probe in frame["processors"].items():
                    effective = probe["effective_tokens"]
                    probe["effective_tokens_differ_positions"] = [i for i in range(max(len(base), len(effective)))
                        if i >= len(base) or i >= len(effective) or base[i] != effective[i]]
                    probe["effective_tokens_differ"] = bool(probe["effective_tokens_differ_positions"])
                    keys = (set(batches["base"]) | set(batches[name])) - allowed
                    different = [k for k in sorted(keys) if k not in batches["base"] or k not in batches[name]
                                 or not equal_value(batches["base"][k], batches[name][k])]
                    probe["differing_keys_outside_state_prompt"] = different
                    probe["confined_to_state_prompt"] = not different
                    confined = confined and not different
                result["frames"].append(frame)
    result["summaries"] = summarize_frames(result["frames"])
    require(confined, "preprocessor changes escape the state/prompt keys")


def reload_checks(root, task, paths, loaded, result):
    from lerobot.processor import (PolicyProcessorPipeline, batch_to_transition, transition_to_batch,
                                   policy_action_to_transition, transition_to_policy_action)

    _, pre, post = loaded["orig"]
    kwargs = (("policy_preprocessor.json", batch_to_transition, transition_to_batch, pre, False),
              ("policy_postprocessor.json", policy_action_to_transition, transition_to_policy_action, post, True))
    agreements = {}
    # The saved device_processor config names the training device ("cuda"); on a CPU-only login
    # node the reload must override it, exactly as evaluation overrides it to its own device. The
    # override touches no statistics.
    cpu = {"device_processor": {"device": "cpu"}}
    for filename, to_transition, to_output, pipeline, is_post in kwargs:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline.save_pretrained(tmp)
            reloaded = PolicyProcessorPipeline.from_pretrained(
                pretrained_model_name_or_path=tmp, config_filename=filename, overrides=dict(cpu),
                to_transition=to_transition, to_output=to_output)
            agreements[filename] = stats_equal(tensor_stats(pipeline, is_post), tensor_stats(reloaded, is_post))
    result["save_reload_per_pipeline"] = agreements
    result["save_reload_agree"] = all(agreements.values())
    stats = json.loads((root / f"lerobot_data/libero_vla_genesis/curated_n200_task{task}/meta/stats.json").read_text())
    overridden = PolicyProcessorPipeline.from_pretrained(
        pretrained_model_name_or_path=str(paths["base"]), config_filename="policy_preprocessor.json",
        overrides={"normalizer_processor": {"stats": stats}, **cpu},
        to_transition=batch_to_transition, to_output=transition_to_batch)
    actual = tensor_stats(overridden)
    flat_base = load_file(str(paths["base"] / PRE))
    expected = {f: {s: torch.tensor(stats[f][s], dtype=torch.float32) for s in STATS} for f in FEATURES}
    result["override_matches_dataset"] = all(torch.equal(actual[f][s], expected[f][s]) for f in FEATURES for s in STATS)
    result["override_differs_from_base"] = {f: any(not torch.equal(actual[f][s], flat_base[f"{f}.{s}"])
                                                  for s in STATS) for f in FEATURES}
    result["override_wins"] = result["override_matches_dataset"] and all(result["override_differs_from_base"].values())
    require(result["save_reload_agree"] and result["override_wins"], "save/reload or override precedence failed")


def inspect_task(args, task):
    root = args.root
    paths = {"base": root / "pi05_libero_ckpt", "orig": original(root, task)}
    if args.hybrids is not None:
        folder = root / args.hybrids
        paths.update({c: folder / f"t{task}_{c}" for c in ("Z10", "Z01", "Z11")})
        paths["Z00rot0"] = folder / "Z00rot0"
    loaded = {}
    report = {"task": task, "timestamp": datetime.now(timezone.utc).isoformat(), "items": {}}

    def run(number, work):
        record = report["items"][str(number)] = {"status": "ERROR"}
        try:
            work(record)
            record["status"] = "PASS"
        except Exception as exc:
            record["error"] = str(exc)
        print(f"STEP0 task={task} item={number} {record['status']} {record.get('error', '')}", flush=True)

    def item1(result):
        result["pipelines"] = {}
        errors = []
        for name, path in paths.items():
            try:
                loaded[name] = load_processors(path, "cpu")
                _, pre, post = loaded[name]
                _, scale, offset = postprocessor_probe(post)
                result["pipelines"][name] = {
                    "identity": identity(path, paths["base"]),
                    "pre": pipeline_record(pre, path), "post": pipeline_record(post, path, True),
                    "probe_scale": scale[0, 0].tolist(), "probe_offset": offset[0, 0].tolist()}
            except Exception as exc:
                errors.append(f"{name}: {exc}")
                result["pipelines"][name] = {"status": "ERROR", "error": str(exc)}
        result["files_read_by_eval"] = files_read_by_eval()
        require(not errors, "; ".join(errors))

    def item2(result):
        post = loaded["orig"][2]
        stats = tensor_stats(post, True)["action"]
        errors, agrees = [], []
        for z in (-1, 0, 1):
            chunk = torch.full((1, 50, 7), float(z))
            actual = unnormalize(post, chunk)
            expected = chunk * stats["std"] + stats["mean"]
            require(bool(torch.isfinite(actual).all()), "nonfinite inverse output")
            errors.append(float((actual - expected).abs().max()))
            agrees.append(bool(torch.allclose(actual, expected, atol=1e-6, rtol=0)))
        result.update(forward=FORWARD, inverse=INVERSE, eps=EPS, floor=False,
                      constant_feature_rule=False, max_abs_error=max(errors), per_z_max_abs_error=errors,
                      inverse_agrees=all(agrees))
        require(all(agrees), "MEAN_STD inverse mismatch")

    def item3(result):
        result["sweeps"] = {name: sweep(triple[2]) for name, triple in loaded.items()}
        result["rotation_scale"] = {name: [(rows[-1]["rotation"][d] - rows[0]["rotation"][d]) / 6
                                                 for d in range(3)] for name, rows in result["sweeps"].items()}
        result["orig_rotation_identically_zero"] = all(r["all_rotation_exactly_zero"] for r in result["sweeps"]["orig"])
        require(result["orig_rotation_identically_zero"], "original rotation not identically zero")

    def item4(result):
        require(set(loaded) == set(paths), "missing processors for matched-observation check")
        matched_observations(root, task, paths, loaded, args.n_standard, result)

    run(1, item1)
    run(2, item2)
    run(3, item3)
    run(4, item4)
    run(5, lambda result: reload_checks(root, task, paths, loaded, result))
    report["status"] = "PASS" if all(r["status"] == "PASS" for r in report["items"].values()) else "ERROR"
    return report


def markdown(reports):
    lines = ["# Normalization pipeline inspection", "",
             "Matched recorded observations; midpoint frames are scripted-controller states. "
             "These summaries do not estimate policy-rollout prevalence.", ""]
    fmt = lambda values: ", ".join(f"{x:.3f}" for x in np.asarray(values).reshape(-1))
    for report in reports:
        items = report["items"]
        lines += [f"## Task {report['task']}", "", "| Processor | State std (8) | Action std (7) | Rotation scale (sweep) |",
                  "|---|---|---|---|"]
        for name, row in items["1"].get("pipelines", {}).items():
            if "pre" not in row:
                lines.append(f"| {name} | ERROR | ERROR | ERROR |")
                continue
            rotation = items["3"].get("rotation_scale", {}).get(name)
            lines.append(f"| {name} | {fmt(row['pre']['tensor_stats']['observation.state']['std'])} | "
                         f"{fmt(row['post']['tensor_stats']['action']['std'])} | {fmt(rotation) if rotation else 'ERROR'} |")
        lines += ["", "| Cell | Frame type | Processor | Frames | Mean lower | Mean upper | Mean endpoint | Token difference fraction |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for row in items["4"].get("summaries", []):
            for name, values in row["processors"].items():
                c = values["mean_counts"]
                lines.append(f"| {row['cell']} | {row['frame_type']} | {name} | {row['frames']} | "
                             f"{c['lower_overflow_dims']:.4f} | {c['upper_overflow_dims']:.4f} | "
                             f"{c['endpoint_bin_dims']:.4f} | {values['effective_tokens_differ_fraction']:.4f} |")
        selection = items["4"].get("selection", {}).get("curated", {})
        lines += ["", f"Missing standard states: {selection.get('missing_states', 'ERROR')}. "
                  f"Duplicate state episodes: {selection.get('duplicate_states', 'ERROR')}.", ""]
        for number, item in items.items():
            lines.append(f"- Item {number}: {item['status']}. {item.get('error', '')}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--tasks", type=int, nargs="+", choices=(0, 5, 8), default=[0, 5, 8])
    parser.add_argument("--out-dir", type=Path, default=Path("results_zero_update"))
    parser.add_argument("--n-standard", type=int, default=20)
    parser.add_argument("--hybrids", type=Path, default=Path("zu_ckpts"))
    args = parser.parse_args()
    reports = []
    try:
        require(args.n_standard > 0, "--n-standard must be positive")
        out = args.root / args.out_dir
        out.mkdir(parents=True, exist_ok=True)
        for task in args.tasks:
            report = inspect_task(args, task)
            reports.append(report)
            (out / f"step0_task{task}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (out / "step0_summary.md").write_text(markdown(reports))
    except Exception as exc:
        print(f"STEP0 status: ERROR {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
