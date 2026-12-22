"""Per-instance random seeds (no-op unless LEROBOT_INSTANCE_SEED is set).

After every environment reset, reseed torch (CPU and CUDA), NumPy and Python's random from
(base seed, instance index, episode number) only. The policy's action-noise draws for an instance then
do not depend on which other instances share the process or on their episode lengths, so two runs of
the same instance under different instructions are paired per instance.
Prints one INSTANCE_SEED line per reset so the log records what was used.
"""
import os
import random

_BASE = os.environ.get("LEROBOT_INSTANCE_SEED")
if _BASE:
    import numpy as np
    import torch
    from lerobot.envs.libero import LiberoEnv

    _base = int(_BASE)
    _orig_reset = LiberoEnv.reset
    _counts = {}

    def _reset(self, *args, **kwargs):
        out = _orig_reset(self, *args, **kwargs)
        tid = int(getattr(self, "task_id", 0))
        ep = _counts.get(tid, 0); _counts[tid] = ep + 1
        seed = (_base * 1000003 + tid * 7919 + ep) % (2 ** 31 - 1)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        print("INSTANCE_SEED task_id=%d episode=%d seed=%d" % (tid, ep, seed), flush=True)
        return out

    LiberoEnv.reset = _reset
    print("[instance_seed] per-instance seeding active, base=%d" % _base, flush=True)
