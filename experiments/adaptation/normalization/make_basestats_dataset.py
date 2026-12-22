#!/usr/bin/env python3
"""Create the dataset-only base-statistics control without changing source inodes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from datetime import datetime, timezone

import torch
from safetensors.torch import load_file

FEATURES = ("action", "observation.state")
STATS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(64 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, name):
    if not condition:
        raise ValueError(name)
    print(f"BASESTATS PASS {name}", flush=True)


def hardlink_tree(src, dst):
    dst.mkdir()
    for entry in sorted(src.iterdir()):
        target = dst / entry.name
        if entry.is_symlink():
            raise ValueError(f"symlink unsupported: {entry}")
        if entry.is_dir():
            hardlink_tree(entry, target)
        elif entry.is_file():
            os.link(entry, target)
            a, b = entry.stat(), target.stat()
            require((a.st_dev, a.st_ino) == (b.st_dev, b.st_ino), f"hardlink {entry}")
        else:
            raise ValueError(f"not a regular file: {entry}")


def create(args):
    src, dst = args.src.resolve(), args.dst.resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError("source and destination must be disjoint trees")
    if args.dst.is_symlink():
        raise ValueError("destination must not be a symlink")
    for name in ("data", "images", "meta"):
        if not (src / name).is_dir():
            raise ValueError(f"missing source directory: {src / name}")
    source_stats = src / "meta/stats.json"
    before = sha256(source_stats)
    stats = json.loads(source_stats.read_text())
    base_hash = sha256(args.base_normalizer)
    base = load_file(str(args.base_normalizer), device="cpu")
    replaced = [f"{feature}.{stat}" for feature in FEATURES for stat in STATS]
    for key in replaced:
        if key not in base or base[key].dtype != torch.float32:
            raise ValueError(f"missing or non-float32 base tensor: {key}")
    if dst.exists():
        if not args.force:
            raise FileExistsError(f"destination exists: {dst}")
        if dst.is_dir():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.mkdir(parents=True)
    for name in ("data", "images"):
        hardlink_tree(src / name, dst / name)
    shutil.copytree(src / "meta", dst / "meta", copy_function=shutil.copy2)
    for path in sorted((src / "meta").rglob("*")):
        if path.is_file():
            copied = dst / "meta" / path.relative_to(src / "meta")
            require(sha256(path) == sha256(copied), f"meta bytes {path.name}")
            a, b = path.stat(), copied.stat()
            require((a.st_dev, a.st_ino) != (b.st_dev, b.st_ino), f"meta real copy {path.name}")
    target = dst / "meta/stats.json"
    target.unlink()
    for feature in FEATURES:
        for stat in STATS:
            stats[feature][stat] = base[f"{feature}.{stat}"].tolist()
    with target.open("x") as stream:
        json.dump(stats, stream, indent=2, allow_nan=False)
        stream.write("\n")
    written = json.loads(target.read_text())
    for feature in FEATURES:
        for stat in STATS:
            key = f"{feature}.{stat}"
            actual = torch.tensor(written[feature][stat], dtype=torch.float32)
            require(torch.equal(actual, base[key]), f"float32 exact {key}")
    require(sha256(source_stats) == before, "source stats byte-unchanged")
    require(sha256(args.base_normalizer) == base_hash, "base normalizer byte-unchanged")
    receipt = {
        "src": str(src), "dst": str(dst),
        "base_normalizer": str(args.base_normalizer.resolve()),
        "base_normalizer_sha256": base_hash, "replaced_keys": replaced,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with (dst / "BASESTATS_RECEIPT.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(f"BASESTATS PASS receipt={dst / 'BASESTATS_RECEIPT.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--base-normalizer", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        create(args)
        return 0
    except Exception as exc:
        print(f"BASESTATS FAIL: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
