#!/usr/bin/env python3
"""Gate effective saved processors, then report action spread as a diagnostic."""

import argparse
from contextlib import nullcontext
import copy
import json
from pathlib import Path

import numpy as np
import torch

from make_basestats_dataset import sha256

PRE = "policy_preprocessor_step_2_normalizer_processor.safetensors"
POST = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"


def observation_batch(item):
    batch = {key: value.clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
             for key, value in item.items() if key.startswith("observation.")}
    batch["task"] = copy.deepcopy(item["task"])
    return batch


def action_tensor(value):
    if isinstance(value, dict):
        value = value.get("action")
    if not isinstance(value, torch.Tensor):
        raise TypeError("postprocessor must return an action tensor or an action dict")
    return value


def unnormalize(post, chunk):
    try:
        return action_tensor(post(chunk.clone()))
    except (TypeError, KeyError, AttributeError, ValueError, RuntimeError) as tensor_error:
        try:
            return action_tensor(post({"action": chunk.clone()}))
        except Exception as dict_error:
            raise RuntimeError(f"postprocessor tensor call: {tensor_error}; dict call: {dict_error}") from dict_error


def load_processors(path, device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(str(path))
    cfg.pretrained_path = str(path)
    cfg.device = device
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=str(path),
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    return cfg, pre, post


def postprocessor_probe(post):
    chunks = {"zero": torch.zeros(1, 50, 7), "minus_one": -torch.ones(1, 50, 7),
              "plus_one": torch.ones(1, 50, 7)}
    for dim in range(7):
        chunk = torch.zeros(1, 50, 7)
        chunk[..., dim] = 1
        chunks[f"unit_{dim}"] = chunk
    outputs = {}
    with torch.inference_mode():
        for name, chunk in chunks.items():
            value = unnormalize(post, chunk).detach().float().cpu()
            if value.shape != (1, 50, 7) or not torch.isfinite(value).all():
                raise ValueError(f"invalid postprocessor probe output: {name}, shape={value.shape}")
            outputs[name] = value
    scale = (outputs["plus_one"] - outputs["minus_one"]) / 2
    return outputs, scale, outputs["zero"]


def find_value(value, key):
    if not isinstance(value, dict):
        return None
    if key in value:
        return value[key]
    for nested in value.values():
        found = find_value(nested, key)
        if found is not None:
            return found
    return None


def capture_preprocessor(pre, path, item):
    """Observe saved steps without replacing normalization or reconstructing a prompt."""
    steps = json.loads((path / "policy_preprocessor.json").read_text())["steps"]
    captured = {}
    def after_step(index, transition):
        name = steps[index]["registry_name"]
        if name == "normalizer_processor":
            state = find_value(transition, "observation.state")
            if isinstance(state, torch.Tensor):
                captured["normalized_state"] = state.detach().float().cpu().clone()
        if name == "pi05_prepare_state_tokenizer_processor_step":
            captured["prompt"] = copy.deepcopy(find_value(transition, "task"))
    # LeRobot's hooks expose the state before state-token preparation and the
    # generated prompt before tokenization can discard or transform its text.
    hooks = getattr(pre, "after_step_hooks", None)
    if hooks is None:
        raise RuntimeError("preprocessor does not expose after_step_hooks for effective-state certification")
    hooks.append(after_step)
    try:
        with torch.inference_mode():
            batch = pre(observation_batch(item))
    finally:
        hooks.remove(after_step)
    if captured.get("prompt") is None:
        captured["prompt"] = batch.get("task")
    prompt = captured.get("prompt")
    if isinstance(prompt, str):
        prompt = [prompt]
    if not isinstance(prompt, (list, tuple)) or not all(isinstance(text, str) for text in prompt):
        raise ValueError("generated task prompt was not exposed by the preprocessor")
    state = captured.get("normalized_state")
    if state is None or not torch.isfinite(state).all():
        raise ValueError("normalized state was not exposed or is nonfinite")
    return {"normalized_state": state.tolist(), "prompt": list(prompt)}


def capability_gate(args, item):
    _, pre, post = load_processors(args.checkpoint, "cpu")
    _, base_pre, base_post = load_processors(args.base_ckpt, "cpu")
    actual, scale, offset = postprocessor_probe(post)
    expected, base_scale, base_offset = postprocessor_probe(base_post)
    pre_probe = capture_preprocessor(pre, args.checkpoint, item)
    base_pre_probe = capture_preprocessor(base_pre, args.base_ckpt, item)
    close = lambda a, b: bool(torch.allclose(a, b, atol=1e-6, rtol=0))
    checks = {"scale_equals_base": close(scale, base_scale),
              "offset_equals_base": close(offset, base_offset),
              "controlled_outputs_equal_base": all(close(actual[k], expected[k]) for k in actual),
              "normalized_state_equals_base": pre_probe["normalized_state"] == base_pre_probe["normalized_state"],
              "prompt_equals_base": pre_probe["prompt"] == base_pre_probe["prompt"],
              "original_rotation_scale_small": bool((scale[..., 3:6].abs() < 1e-6).all())}
    required = (list(checks)[:-1] if args.expect == "base" else ["original_rotation_scale_small"])
    passed = all(checks[key] for key in required)
    for key in required:
        print(f"ROTCHECK gate {'PASS' if checks[key] else 'FAIL'} {key}", flush=True)
    return {"status": "PASS" if passed else "FAIL", "expect": args.expect,
            "atol": 1e-6, "rtol": 0, "checks": checks, "required_checks": required,
            "scale": scale[0, 0].tolist(), "offset": offset[0, 0].tolist(),
            "base_scale": base_scale[0, 0].tolist(), "base_offset": base_offset[0, 0].tolist(),
            "probe_outputs": {key: value.tolist() for key, value in actual.items()},
            "base_probe_outputs": {key: value.tolist() for key, value in expected.items()},
            "preprocessor_probe": pre_probe, "base_preprocessor_probe": base_pre_probe,
            "frame_index": 0, "raw_state": item["observation.state"].tolist(),
            "raw_task": item["task"]}


def summary(chunks):
    flat = chunks.reshape(-1, 7).double()
    return {"mean": flat.mean(0).tolist(), "std": flat.std(0, correction=0).tolist()}


def behaviour(args, dataset):
    from lerobot.policies.factory import make_policy

    cfg, pre, post = load_processors(args.checkpoint, args.device)
    policy = make_policy(cfg=cfg, ds_meta=dataset.meta)
    policy.eval()
    frames = np.linspace(0, len(dataset) - 1, min(args.n_frames, len(dataset)), dtype=int).tolist()
    normalized, physical = [], []
    use_bf16 = str(getattr(cfg, "dtype", "")) in ("bfloat16", "torch.bfloat16")
    device_type = torch.device(args.device).type
    with torch.inference_mode():
        for index in frames:
            batch = pre(observation_batch(dataset[index]))
            torch.manual_seed(args.seed)
            context = torch.autocast(device_type=device_type, dtype=torch.bfloat16) if use_bf16 else nullcontext()
            with context:
                chunk = policy.predict_action_chunk(batch)
            if chunk.shape != (1, 50, 7):
                raise ValueError(f"unexpected action chunk shape: {tuple(chunk.shape)}")
            output = unnormalize(post, chunk)
            if output.shape != chunk.shape:
                raise ValueError(f"unexpected unnormalized shape: {tuple(output.shape)}")
            if not torch.isfinite(chunk).all() or not torch.isfinite(output).all():
                raise ValueError(f"nonfinite action chunk at dataset frame {index}")
            normalized.append(chunk.detach().float().cpu())
            physical.append(output.detach().float().cpu())
    normal, unnormal = torch.cat(normalized, dim=0), torch.cat(physical, dim=0)
    return {"status": "OK", "frames": frames, "seed": args.seed, "shape": list(normal.shape),
            "normalized": summary(normal), "unnormalized": summary(unnormal)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-ckpt", type=Path, default=Path("pi05_libero_ckpt"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--n-frames", type=int, default=16)
    parser.add_argument("--expect", choices=("base", "original"), default="base")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-behaviour", action="store_true")
    args = parser.parse_args()
    out = args.out or args.checkpoint / "ROTATION_CHECK.json"
    report = {"gate": {"status": "ERROR"}, "diagnostic": {"status": "SKIPPED"}, "identity": {}}
    rc = 1
    try:
        if args.n_frames < 1:
            raise ValueError("--n-frames must be positive")
        for label, path in (("checkpoint", args.checkpoint), ("base", args.base_ckpt)):
            report["identity"][label] = {
                "path": str(path.resolve()), "resolved_step_dir": str(path.parent.resolve()),
                "sha256": {name: sha256(path / name) for name in (PRE, POST)},
            }
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        repo_id = "local/libero-" + args.dataset.name.replace("_", "-")
        dataset = LeRobotDataset(repo_id, root=args.dataset)
        if len(dataset) == 0:
            raise ValueError("empty dataset")
        report["gate"] = capability_gate(args, dataset[0])
        rc = 0 if report["gate"]["status"] == "PASS" else 2
        if not args.skip_behaviour:
            try:
                report["diagnostic"] = behaviour(args, dataset)
                print("ROTCHECK diagnostic OK", flush=True)
            except Exception as exc:
                # Behaviour never decides the gate, including infrastructure or
                # finite-value errors. Keep those distinct from measured spread.
                report["diagnostic"] = {"status": "ERROR", "error": str(exc)}
                print(f"ROTCHECK diagnostic ERROR: {exc}", flush=True)
    except Exception as exc:
        report["gate"] = {"status": "ERROR", "error": str(exc)}
        print(f"ROTCHECK gate ERROR: {exc}", flush=True)
    report["status"] = "PASS" if rc == 0 else "FAIL"
    try:
        with out.open("w") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except Exception as exc:
        print(f"ROTCHECK receipt ERROR: {exc}", flush=True)
        rc = 1
    scale = report["gate"].get("scale", [None] * 7)[3:6]
    spread = report["diagnostic"].get("unnormalized", {}).get("std", [None] * 7)[3:6]
    print(f"ROTCHECK {'PASS' if rc == 0 else 'FAIL'} scale_rot={scale} spread_rot={spread}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
