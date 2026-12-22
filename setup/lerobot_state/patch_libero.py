"""Patch LeRobot's envs/libero.py::get_task_init_states with the RS_* object-translation hook.

A site-packages patch is fragile (a venv rebuild or a LeRobot version change silently reverts or
mis-applies it), so this script (1) records the target file's pre-patch sha256 and the LeRobot
version, (2) saves a unified diff of the change, (3) after patching, runs a smoke test that
imports get_task_init_states and asserts RS_DX actually shifts the states, and (4) writes a
provenance JSON next to the patched file. It fails loudly on any mismatch.

Usage: python patch_libero.py <path-to-lerobot/envs/libero.py>
Re-run after any environment change. Verify anytime with: grep -c _rs_apply_shift <file>  (expect >=1).
"""
import sys
import os
import hashlib
import json
import difflib

f = sys.argv[1]
orig = open(f).read()
pre_sha = hashlib.sha256(orig.encode()).hexdigest()

try:
    import lerobot
    lerobot_ver = getattr(lerobot, "__version__", "unknown")
except Exception:
    lerobot_ver = "unknown"

if "_rs_apply_shift" not in orig:
    helper = (
        'def _rs_apply_shift(states, task_i):\n'
        '    """LIBERO-Object: shift a target object off-support via env vars (reversible; no-op if unset)."""\n'
        '    import os\n'
        '    import numpy as np\n'
        '    dx = float(os.environ.get("RS_DX", "0"))\n'
        '    dy = float(os.environ.get("RS_DY", "0"))\n'
        '    idx = int(os.environ.get("RS_IDX", "10"))\n'
        '    tgt = os.environ.get("RS_TASK", "")\n'
        '    if (dx or dy) and (tgt == "" or str(task_i) == tgt):\n'
        '        st = np.array(states).copy()\n'
        '        st[:, idx] += dx\n'
        '        st[:, idx + 1] += dy\n'
        '        return st\n'
        '    return states\n\n\n'
        'def get_task_init_states('
    )
    s = orig.replace("def get_task_init_states(", helper, 1)
    old = "        init_states_path = root / task.problem_folder / filename.name\n        return torch.load(init_states_path, weights_only=False)  # nosec B614"
    new = "        init_states_path = root / task.problem_folder / filename.name\n        return _rs_apply_shift(torch.load(init_states_path, weights_only=False), i)  # nosec B614"
    assert old in s, "PATCH_FAIL return block not found; lerobot libero.py structure changed, inspect before forcing"
    s = s.replace(old, new, 1)
    open(f, "w").write(s)
    post_sha = hashlib.sha256(s.encode()).hexdigest()
    # save the diff for the record
    diff = "".join(difflib.unified_diff(orig.splitlines(True), s.splitlines(True),
                                        fromfile="libero.py.orig", tofile="libero.py.patched"))
    open(os.path.join(os.path.dirname(f) or ".", "rs_shift_hook.diff"), "w").write(diff)
    print("HOOK inserted")
else:
    post_sha = pre_sha
    print("already hooked")

# provenance record
prov = {"target": os.path.abspath(f), "lerobot_version": lerobot_ver,
        "pre_patch_sha256": pre_sha, "post_patch_sha256": post_sha,
        "hook": "_rs_apply_shift", "env_vars": ["RS_DX", "RS_DY", "RS_IDX", "RS_TASK"]}
open(os.path.join(os.path.dirname(f) or ".", "rs_shift_hook_provenance.json"), "w").write(json.dumps(prov, indent=1))

# SMOKE TEST: RS_DX must actually shift the loaded states
try:
    os.environ["RS_DX"] = "0.1"; os.environ["RS_TASK"] = "0"; os.environ["RS_IDX"] = "10"
    from libero.libero import benchmark
    import lerobot.envs.libero as L
    import numpy as np
    suite = benchmark.get_benchmark_dict()["libero_object"]()
    base = os.environ.pop("RS_DX"); s0 = np.asarray(L.get_task_init_states(suite, 0)).copy()  # unshifted
    os.environ["RS_DX"] = "0.1"; s1 = np.asarray(L.get_task_init_states(suite, 0))              # shifted
    delta = float(s1[0, 10] - s0[0, 10])
    assert abs(delta - 0.1) < 1e-4, f"SMOKE_FAIL RS_DX shift not applied (delta={delta})"
    print(f"SMOKE_PASS RS_DX=0.1 shifts idx10 by {delta:+.4f}; provenance written")
except ImportError:
    print("SMOKE_SKIP (libero/lerobot not importable here; run the grep check in the evaluation environment)")
finally:
    for k in ("RS_DX", "RS_TASK", "RS_IDX"):
        os.environ.pop(k, None)
