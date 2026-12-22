#!/usr/bin/env python3
"""Build and gate the approved zero-update checkpoint directories, without training."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCHDYNAMO_DISABLE"):
    os.environ[_key] = "1"

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from check_rotation_output import load_processors, postprocessor_probe, unnormalize
from make_basestats_dataset import sha256
from inspect_normalization_pipeline import (
    PRE, POST, FILES, FEATURES, STATS, SWEEP, original, tensor_stats,
    evaluation_config, tokenizer_config, files_read_by_eval, jsonable,
)


def require(condition, name, checks=None):
    passed = bool(condition)
    if checks is not None:
        checks[name] = passed
    if not passed:
        raise ValueError(name)
    print(f"ZU_CHECK PASS {name}", flush=True)


def source_identity(path):
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def demo_identity(root, task):
    checkpoints = [original(root, task, seed) for seed in (1, 2, 3)]
    records = {str(seed): source_identity(path / PRE) for seed, path in zip((1, 2, 3), checkpoints)}
    require(len({r["sha256"] for r in records.values()}) == 1, f"task={task} three original preprocessor hashes equal")
    stats_path = root / f"lerobot_data/libero_vla_genesis/curated_n200_task{task}/meta/stats.json"
    stats = json.loads(stats_path.read_text())
    comparisons = {}
    # JSON and safetensors hashes cannot be equal across serialization formats.
    # Assert equality of their float32 CONTENT for both processor files instead.
    for filename in (PRE, POST):
        flat = load_file(str(checkpoints[0] / filename), device="cpu")
        comparisons[filename] = {}
        for feature in FEATURES:
            for stat in STATS:
                key = f"{feature}.{stat}"
                equal = flat[key].dtype == torch.float32 and torch.equal(
                    flat[key], torch.tensor(stats[feature][stat], dtype=torch.float32))
                comparisons[filename][key] = equal
        require(all(comparisons[filename].values()), f"task={task} {filename} dataset float32 content equal")
    return {"original_preprocessors_by_seed": records, "three_seed_sha256_equal": True,
            "dataset_stats": source_identity(stats_path), "dataset_content_checks": comparisons,
            "dataset_content_equal": True}


def rot0_tensors(base):
    tensors = load_file(str(base / POST), device="cpu")
    tensors = {key: value.clone() for key, value in tensors.items()}
    for stat in ("mean", "std"):
        require(tensors[f"action.{stat}"].shape == (7,), f"base action.{stat} shape")
        tensors[f"action.{stat}"][3:6] = 0
    return tensors


def full_output_equality(post, base_post):
    records = []
    chunks = []
    for z in SWEEP:
        chunk = torch.zeros(1, 50, 7)
        chunk[..., 3:6] = z
        chunks.append((f"sweep_{z}", chunk))
    generator = torch.Generator().manual_seed(0)
    chunks.extend((f"random_{i}", torch.randn((1, 50, 7), generator=generator)) for i in range(8))
    for name, chunk in chunks:
        actual = unnormalize(post, chunk)
        base_output = unnormalize(base_post, chunk)
        expected = base_output.clone()
        expected[..., 3:6] = 0
        finite = bool(torch.isfinite(chunk).all() and torch.isfinite(actual).all()
                      and torch.isfinite(base_output).all())
        equal = actual.shape == chunk.shape and torch.equal(actual, expected)
        records.append({"probe": name, "finite": finite, "torch_equal": equal,
                        "rotation_exactly_zero": bool((actual[..., 3:6] == 0).all())})
    return {"passed": all(r["finite"] and r["torch_equal"] and r["rotation_exactly_zero"] for r in records),
            "seed": 0, "random_chunks": 8, "shape": [1, 50, 7], "probes": records}


def safe_destination(dst, protected, force):
    require(not dst.is_symlink(), f"destination is not a symlink: {dst}")
    resolved = dst.resolve()
    for source in protected:
        source = source.resolve()
        require(resolved != source and source not in resolved.parents and resolved not in source.parents,
                f"disjoint source and destination: {dst} / {source}")
    if dst.exists():
        require(force, f"destination exists (use --force): {dst}")
        require(dst.is_dir(), f"destination is a directory: {dst}")
        shutil.rmtree(dst)
    dst.mkdir(parents=True)


def build(root, dst, task, condition, demo, base, base_hashes, base_loaded, source_lines, protected, force):
    st = (base / "model.safetensors").stat()
    base_model_stat = (st.st_size, st.st_mtime_ns, st.st_ino)
    safe_destination(dst, protected, force)
    receipt = {"task": task, "condition": condition, "status": "FAIL",
               "timestamp": datetime.now(timezone.utc).isoformat(), "gate_checks": {},
               "sources": {}, "demo_verification": demo, "files_read_by_eval": source_lines,
               "base_sha256_before": base_hashes}
    checks = receipt["gate_checks"]
    try:
        orig = original(root, task) if task is not None else base
        pre_src = orig / PRE if condition in ("Z10", "Z11") else base / PRE
        post_src = orig / POST if condition in ("Z01", "Z11") else base / POST
        for filename in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
            shutil.copy2(base / filename, dst / filename)
            receipt["sources"][filename] = source_identity(base / filename)
        model = dst / "model.safetensors"
        try:
            os.link(base / "model.safetensors", model)
            receipt["model_transfer"] = {"method": "hardlink"}
        except OSError as exc:
            shutil.copy2(base / "model.safetensors", model)
            receipt["model_transfer"] = {"method": "copy", "hardlink_error": str(exc)}
            print(f"ZU_CHECK COPY_FALLBACK {model}: {exc}", flush=True)
        receipt["sources"]["model.safetensors"] = {
            "path": str((base / "model.safetensors").resolve()), "sha256": base_hashes["model.safetensors"]}
        shutil.copy2(pre_src, dst / PRE)
        receipt["sources"][PRE] = source_identity(pre_src)
        receipt["sources"][POST] = source_identity(post_src)
        expected_pre = load_file(str(pre_src), device="cpu")
        if condition == "Z00rot0":
            expected_post = rot0_tensors(base)
            with safe_open(str(base / POST), framework="pt", device="cpu") as stream:
                metadata = stream.metadata()
            # dst/POST does not exist. Never open a base file or a hardlink for writing.
            require(not (dst / POST).exists(), "rot0 postprocessor is a new file", checks)
            save_file(expected_post, str(dst / POST), metadata=metadata)
            with safe_open(str(dst / POST), framework="pt", device="cpu") as stream:
                require(stream.metadata() == metadata, "rot0 safetensors metadata preserved", checks)
            receipt["rot0_edits"] = {"action.mean[3:6]": 0, "action.std[3:6]": 0,
                                     "other_stats_unchanged": True,
                                     "note": "MEAN_STD inverse uses only mean/std: tensor * std + mean; no epsilon or floor."}
        else:
            shutil.copy2(post_src, dst / POST)
            expected_post = load_file(str(post_src), device="cpu")
        for filename in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
            require((dst / filename).read_bytes() == (base / filename).read_bytes(),
                    f"base byte identity {filename}", checks)
        cfg = evaluation_config(dst)
        receipt["evaluation_config"] = cfg
        require(tokenizer_config(dst) == tokenizer_config(base), "tokenizer identical to base", checks)
        require(cfg["tokenizer_name"] == "Shangy/extracted_paligemma_pi05" and cfg["max_length"] == 200,
                "fixed tokenizer dependency", checks)
        base_cfg = evaluation_config(base)
        require(cfg == base_cfg, "saved evaluation configuration equals base", checks)
        require(isinstance(cfg["n_action_steps"], int) and 1 <= cfg["n_action_steps"] <= cfg["chunk_size"],
                "checkpoint horizon valid before runner override", checks)
        require(cfg["effective_n_action_steps"] == 5 and cfg["chunk_size"] >= 5,
                "effective runner horizon is 5 (campaign manifest must also assert)", checks)
        require(cfg["normalization_mapping"].get("ACTION") == "MEAN_STD", "action uses MEAN_STD", checks)
        _, pre, post = load_processors(dst, "cpu")
        pre_stats, post_stats = tensor_stats(pre), tensor_stats(post, True)
        for feature, actual, intended in (("observation.state", pre_stats, expected_pre),
                                          ("action", post_stats, expected_post)):
            for stat in STATS:
                require(torch.equal(actual[feature][stat], intended[f"{feature}.{stat}"]),
                        f"in-memory {feature}.{stat} equals intended source", checks)
        receipt["in_memory"] = {
            "pre": {f: {s: jsonable(pre_stats[f][s]) for s in ("mean", "std")} for f in FEATURES},
            "post": {f: {s: jsonable(post_stats[f][s]) for s in ("mean", "std")} for f in FEATURES}}
        actual, scale, offset = postprocessor_probe(post)
        base_outputs, base_scale, base_offset = base_loaded
        receipt["probe"] = {"scale": scale[0, 0].tolist(), "offset": offset[0, 0].tolist(),
                            "base_scale": base_scale[0, 0].tolist(), "base_offset": base_offset[0, 0].tolist()}
        if condition in ("Z01", "Z11"):
            require(bool((scale[..., 3:6] == 0).all()), "demo rotation scale exactly zero", checks)
        elif condition == "Z10":
            require(torch.equal(scale, base_scale) and torch.equal(offset, base_offset)
                    and all(torch.equal(actual[k], base_outputs[k]) for k in actual),
                    "Z10 decoder equals base exactly", checks)
        else:
            # Certification is complete-output equality, never a scale threshold.
            equality = full_output_equality(post, load_processors(base, "cpu")[2])
            receipt["rot0_full_output_equality"] = equality
            receipt["probe"]["rotation_scale_exactly_zero"] = bool((scale[..., 3:6] == 0).all())
            receipt["probe"]["rotation_offset_exactly_zero"] = bool((offset[..., 3:6] == 0).all())
            require(equality["passed"], "rot0_full_output_equality", checks)
        a, b = model.stat(), (base / "model.safetensors").stat()
        receipt["model_inode"] = {"st_dev": a.st_dev, "st_ino": a.st_ino,
                                  "base_st_dev": b.st_dev, "base_st_ino": b.st_ino,
                                  "identical": (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)}
        if receipt["model_transfer"]["method"] == "hardlink":
            require(receipt["model_inode"]["identical"], "model inode identity", checks)
        # The weights are the same inode as the base file (7.5 GB); hashing them once per directory
        # would cost about an hour on GPFS for no information. Reuse the base hash when the inode is
        # identical and hash only when the file had to be copied.
        receipt["sha256"] = {p.name: (base_hashes["model.safetensors"]
                                      if p.name == "model.safetensors" and receipt["model_inode"]["identical"]
                                      else sha256(p))
                             for p in sorted(dst.iterdir()) if p.is_file()}
        require(receipt["sha256"]["model.safetensors"] == base_hashes["model.safetensors"],
                "model bytes equal base", checks)
        receipt["status"] = "PASS"
    except Exception as exc:
        receipt["error"] = str(exc)
        print(f"ZU_CHECK FAIL {dst}: {exc}", flush=True)
    finally:
        try:
            # Small base files are re-hashed after every build; the 7.5 GB weights are checked by
            # size/mtime/inode here and re-hashed once by main() after all builds.
            after = {}
            for name in base_hashes:
                if name == "model.safetensors":
                    st = (base / name).stat()
                    after[name] = base_hashes[name] if (st.st_size, st.st_mtime_ns, st.st_ino) == base_model_stat else "CHANGED"
                else:
                    after[name] = sha256(base / name)
            receipt["base_sha256_after"] = after
            require(after == base_hashes, "all base files unchanged", checks)
        except Exception as exc:
            receipt["status"] = "FAIL"
            receipt["base_integrity_error"] = str(exc)
        # Include hashes for partially built failures, but exclude this receipt itself.
        if "sha256" not in receipt:
            receipt["sha256"] = {p.name: sha256(p) for p in sorted(dst.iterdir())
                                 if p.is_file() and p.name != "model.safetensors"}
        (dst / "ZU_RECEIPT.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(f"ZU {dst} {receipt['status']}", flush=True)
    return receipt["status"] == "PASS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--tasks", type=int, nargs="+", choices=(0, 5, 8), default=[0, 5, 8])
    parser.add_argument("--out", type=Path, default=Path("zu_ckpts"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        require(len(set(args.tasks)) == len(args.tasks), "tasks unique")
        root, out = args.root.resolve(), args.root / args.out
        base = root / "pi05_libero_ckpt"
        # Hash every base file, including train_config.json and README.md.
        base_hashes = {p.name: sha256(p) for p in sorted(base.iterdir()) if p.is_file()}
        require(set(FILES) <= set(base_hashes), "base checkpoint complete")
        source_lines = files_read_by_eval()
        base_loaded = postprocessor_probe(load_processors(base, "cpu")[2])
        protected = [base] + [original(root, t, s) for t in args.tasks for s in (1, 2, 3)]
        protected += [root / f"lerobot_data/libero_vla_genesis/curated_n200_task{t}" for t in args.tasks]
        destinations = [out / f"t{t}_{c}" for t in args.tasks for c in ("Z10", "Z01", "Z11")] + [out / "Z00rot0"]
        for dst in destinations:
            require(not dst.is_symlink() and (args.force or not dst.exists()), f"destination available: {dst}")
        passed = True
        for task in args.tasks:
            try:
                demo = demo_identity(root, task)
            except Exception as exc:
                print(f"ZU task={task} FAIL {exc}", flush=True)
                passed = False
                continue
            for condition in ("Z10", "Z01", "Z11"):
                passed = build(root, out / f"t{task}_{condition}", task, condition, demo, base,
                               base_hashes, base_loaded, source_lines, protected, args.force) and passed
        passed = build(root, out / "Z00rot0", None, "Z00rot0", None, base, base_hashes,
                       base_loaded, source_lines, protected, args.force) and passed
        final_model_hash = sha256(base / "model.safetensors")
        require(final_model_hash == base_hashes["model.safetensors"],
                "base model.safetensors sha256 unchanged after all builds")
        return 0 if passed else 1
    except Exception as exc:
        print(f"ZU FAIL {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
