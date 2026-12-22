"""Control when Python's cyclic garbage collector runs relative to the simulator's rollouts.

Automatic collections during a rollout are followed, for some (policy, chunk) pairs, by a silent
abort inside the NVIDIA EGL library on the next pixel read. Modes (LEROBOT_GC_MODE):
  ""        : default; also honours LEROBOT_GC_AT_RESET (default "1": collect right after reset)
              and LEROBOT_GC_JITTER=<k> (raise the first-generation threshold by 100*k)
  "disable" : gc.disable() for the whole run; an explicit collection after every reset
  "saveall" : diagnostic; gc.set_debug(DEBUG_SAVEALL) keeps collected objects in gc.garbage
              instead of finalizing them, and every LiberoEnv.step reports the step index and the
              types of newly collected objects (those with finalizers, and those from mujoco,
              robosuite, OpenGL or ctypes) so the object whose finalizer trips the driver is named.
Rendering itself is untouched in every mode.
"""
import gc
import os

mode = os.environ.get("LEROBOT_GC_MODE", "")
j = int(os.environ.get("LEROBOT_GC_JITTER", "0") or 0)
if j:
    t0, t1, t2 = gc.get_threshold()
    gc.set_threshold(t0 + 100 * j, t1, t2)
    print(f"[gc_at_reset] collection threshold shifted to {gc.get_threshold()}", flush=True)

from lerobot.envs.libero import LiberoEnv  # noqa: E402

_orig_reset = LiberoEnv.reset
_orig_step = LiberoEnv.step

if mode == "disable":
    gc.disable()

    def _reset(self, *args, **kwargs):
        out = _orig_reset(self, *args, **kwargs)
        gc.collect()
        return out

    LiberoEnv.reset = _reset
    print("[gc_at_reset] automatic collection DISABLED; explicit collection after each reset", flush=True)

elif mode == "saveall":
    gc.set_debug(gc.DEBUG_SAVEALL)
    _state = {"seen": 0, "step": 0, "collections": 0}

    def _on_gc(phase, info):
        if phase == "stop":
            _state["collections"] += 1
            print(f"[gc_saveall] collection #{_state['collections']} gen={info['generation']} collected={info['collected']} at step {_state['step']}", flush=True)

    gc.callbacks.append(_on_gc)

    def _report():
        new = gc.garbage[_state["seen"]:]
        _state["seen"] = len(gc.garbage)
        if not new:
            return
        kinds = {}
        for o in new:
            t = type(o)
            m = getattr(t, "__module__", "") or ""
            name = f"{m}.{t.__name__}"
            interesting = hasattr(t, "__del__") or any(k in m for k in ("mujoco", "robosuite", "OpenGL", "ctypes", "libero"))
            if interesting:
                kinds[name] = kinds.get(name, 0) + 1
        if kinds:
            print(f"[gc_saveall] step {_state['step']}: newly collected objects with finalizers or GL ties: {kinds}", flush=True)
        else:
            print(f"[gc_saveall] step {_state['step']}: {len(new)} newly collected objects, none with finalizers or GL ties", flush=True)

    def _step(self, action):
        out = _orig_step(self, action)
        _state["step"] += 1
        _report()
        return out

    def _reset(self, *args, **kwargs):
        out = _orig_reset(self, *args, **kwargs)
        _state["step"] = 0
        _report()
        return out

    LiberoEnv.step = _step
    LiberoEnv.reset = _reset
    print("[gc_at_reset] SAVEALL diagnostic: collected objects are retained and reported per step", flush=True)

elif os.environ.get("LEROBOT_GC_AT_RESET", "1") != "0":

    def _reset(self, *args, **kwargs):
        out = _orig_reset(self, *args, **kwargs)
        gc.collect()
        return out

    LiberoEnv.reset = _reset
    print("[gc_at_reset] stale objects are collected at reset", flush=True)
