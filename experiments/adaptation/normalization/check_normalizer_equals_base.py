#!/usr/bin/env python3
"""Certify dataset statistics or a saved checkpoint and its training recipe."""

import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import socket

import torch
from safetensors.torch import load_file

from make_basestats_dataset import FEATURES, STATS, sha256

PRE = "policy_preprocessor_step_2_normalizer_processor.safetensors"
POST = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def files_under(root):
    require(root.is_dir(), f"missing directory: {root}")
    files = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), f"symlink unsupported: {path}")
        if path.is_file():
            files[str(path.relative_to(root))] = path
        else:
            require(path.is_dir(), f"not a regular file: {path}")
    return files


def dataset_check(args):
    require(args.base_normalizer is not None, "--base-normalizer is required with --dataset")
    stats = json.loads((args.dataset / "meta/stats.json").read_text())
    base = load_file(str(args.base_normalizer), device="cpu")
    for feature in FEATURES:
        for stat in STATS:
            key = f"{feature}.{stat}"
            require(key in base, f"missing base key: {key}")
            value = torch.tensor(stats[feature][stat], dtype=torch.float32)
            require(base[key].dtype == torch.float32 and torch.equal(value, base[key]),
                    f"statistics differ: {key}")
            print(f"NORMCHECK dataset PASS {key}", flush=True)
    if args.src_dataset is None:
        return
    for name in ("data", "images", "meta"):
        src = files_under(args.src_dataset / name)
        dst = files_under(args.dataset / name)
        require(src.keys() == dst.keys(), f"{name} file inventory differs")
        for relative, original in src.items():
            target = dst[relative]
            if name != "meta":
                a, b = original.stat(), target.stat()
                require((a.st_dev, a.st_ino) == (b.st_dev, b.st_ino),
                        f"not the same inode: {name}/{relative}")
            elif relative == "stats.json":
                old = json.loads(original.read_text())
                other_old = {k: v for k, v in old.items() if k not in FEATURES}
                other_new = {k: v for k, v in stats.items() if k not in FEATURES}
                require(other_old == other_new, "undeclared stats.json changes")
            else:
                require(sha256(original) == sha256(target), f"meta bytes differ: {relative}")
        print(f"NORMCHECK dataset PASS {name} identity ({len(src)} files)", flush=True)


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, passed, **details):
        self.items.append({"name": name, "status": "PASS" if passed else "FAIL", **details})
        reason = details.get("error", "")
        print(f"NORMCHECK checkpoint {'PASS' if passed else 'FAIL'} {name} {reason}".rstrip(),
              flush=True)

    def run(self, name, function):
        start = len(self.items)
        try:
            details = function()
            passed = all(item["status"] == "PASS" for item in self.items[start:])
            self.add(name, passed, **(details or {}))
        except Exception as exc:
            self.add(name, False, error=str(exc))


def compare_tensors(checks, checkpoint, base, filename, features):
    actual = load_file(str(checkpoint / filename), device="cpu")
    expected = load_file(str(base / filename), device="cpu")
    prefixes = tuple(f"{feature}." for feature in features)
    actual_keys = {key for key in actual if key.startswith(prefixes)}
    expected_keys = {key for key in expected if key.startswith(prefixes)}
    required = {f"{feature}.{stat}" for feature in features for stat in STATS}
    checks.add(f"{filename}:keys", actual_keys == expected_keys and required <= expected_keys,
               actual=sorted(actual_keys), expected=sorted(expected_keys), required=sorted(required))
    for key in sorted(actual_keys | expected_keys):
        a, b = actual.get(key), expected.get(key)
        same_shape = a is not None and b is not None and a.shape == b.shape
        difference = None
        if same_shape:
            delta = (a.double() - b.double()).abs()
            if torch.isfinite(delta).all():
                difference = delta.max().item() if delta.numel() else 0.0
        passed = (same_shape and a.dtype == b.dtype == torch.float32 and torch.equal(a, b))
        checks.add(f"{filename}:{key}", bool(passed), max_abs_difference=difference)


def processor_structure(checkpoint, base, filename):
    actual = json.loads((checkpoint / filename).read_text())
    expected = json.loads((base / filename).read_text())
    def canonical(document):
        steps = copy.deepcopy(document["steps"])
        require(isinstance(steps, list) and bool(steps), f"missing steps: {filename}")
        result = []
        for step in steps:
            name, config = step["registry_name"], step["config"]
            if name == "device_processor":
                config.pop("device", None)
            result.append({"registry_name": name, "config": config})
        return result
    left, right = canonical(actual), canonical(expected)
    require(left == right, f"step order, registry_name or config differs: {filename}")
    names = [step["registry_name"] for step in left]
    if filename == "policy_preprocessor.json":
        require(names.index("normalizer_processor") <
                names.index("pi05_prepare_state_tokenizer_processor_step"),
                "normalizer must precede state tokenizer")
    return {"steps": left}


def leaves(value, prefix=""):
    if isinstance(value, dict) and value:
        result = {}
        for key, item in value.items():
            result.update(leaves(item, f"{prefix}.{key}" if prefix else key))
        return result
    if isinstance(value, list) and value:
        result = {}
        for i, item in enumerate(value):
            result.update(leaves(item, f"{prefix}.{i}"))
        return result
    return {prefix: value}


def compare_train_config(checks, path, reference, smoke):
    actual = json.loads(path.read_text())
    original = json.loads(reference.read_text())
    a, b = leaves(actual), leaves(original)
    different = [key for key in sorted(a.keys() | b.keys())
                 if key not in a or key not in b or a[key] != b[key]]
    allowed = {"dataset.root", "dataset.repo_id", "output_dir", "job_name", "checkpoint_path"}
    if smoke:
        allowed.add("steps")
    forbidden = [key for key in different if key not in allowed and not key.startswith("wandb.")]
    checks.add("train_config.diff", not forbidden, differing_leaf_paths=different,
               forbidden_leaf_paths=forbidden,
               differences=[{"path": key, "checkpoint": a.get(key), "reference": b.get(key),
                             "checkpoint_present": key in a, "reference_present": key in b}
                            for key in different])
    checks.add("train_config.seed", "seed" in actual and "seed" in original and
               actual["seed"] == original["seed"], checkpoint=actual.get("seed"),
               reference=original.get("seed"))
    checks.add("train_config.policy.pretrained_path",
               a.get("policy.pretrained_path") == b.get("policy.pretrained_path") == "pi05_libero_ckpt",
               checkpoint=a.get("policy.pretrained_path"), reference=b.get("policy.pretrained_path"))


def checkpoint_check(args):
    checks = Checks()
    ckpt = args.checkpoint
    identity = {"resolved_step_dir": os.path.realpath(ckpt.parent),
                "checkpoint": os.path.realpath(ckpt), "hostname": socket.gethostname(),
                "sha256": {}, "gpu": None}
    for filename, features in ((PRE, FEATURES), (POST, ("action",))):
        checks.run(f"{filename}:comparison", lambda f=filename, fs=features:
                   compare_tensors(checks, ckpt, args.base_ckpt, f, fs))
    for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
        checks.run(filename, lambda f=filename: processor_structure(ckpt, args.base_ckpt, f))
    if args.reference_train_config:
        checks.run("train_config", lambda: compare_train_config(
            checks, ckpt / "train_config.json", args.reference_train_config, args.smoke))
    for filename in (PRE, POST, "config.json", "train_config.json", "model.safetensors",
                     "policy_preprocessor.json", "policy_postprocessor.json"):
        def hash_file(f=filename):
            identity["sha256"][f] = sha256(ckpt / f)
        checks.run(f"identity:{filename}", hash_file)
    def runtime_identity():
        try:
            import lerobot
            version = getattr(lerobot, "__version__", None)
        except ImportError:
            version = None
        identity["lerobot_version"] = version or importlib.metadata.version("lerobot")
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            identity["gpu"] = {"name": torch.cuda.get_device_name(0), "uuid": str(properties.uuid)}
    checks.run("identity:runtime", runtime_identity)
    status = "PASS" if all(item["status"] == "PASS" for item in checks.items) else "FAIL"
    out = args.out or ckpt / "NORMALIZER_CHECK.json"
    with out.open("w") as stream:
        json.dump({"status": status, "checks": checks.items, "identity": identity},
                  stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"NORMCHECK checkpoint {status}", flush=True)
    return 0 if status == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset", type=Path)
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--base-normalizer", type=Path)
    parser.add_argument("--src-dataset", type=Path)
    parser.add_argument("--base-ckpt", type=Path, default=Path("pi05_libero_ckpt"))
    parser.add_argument("--reference-train-config", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    name = "dataset" if args.dataset else "checkpoint"
    try:
        if args.dataset:
            dataset_check(args)
            print("NORMCHECK dataset PASS", flush=True)
            return 0
        return checkpoint_check(args)
    except Exception as exc:
        print(f"NORMCHECK {name} FAIL: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
