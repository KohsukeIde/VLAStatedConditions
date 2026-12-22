"""Reuse one host buffer per render context and image size for MuJoCo's pixel readback.

robosuite's MjRenderContext.read_pixels allocates a fresh numpy buffer on every call and hands it
to mjr_readPixels (glReadPixels). If the GL driver pins host pages for the readback transfer and
keys that by address, a buffer freed by glibc and later re-mapped at the same address can trip a
driver-internal check. This wrapper keeps the buffers alive and returns copies, so callers see
exactly the same arrays as before. Enabled by LEROBOT_REUSE_READBUF=1.
"""
import os

if os.environ.get("LEROBOT_REUSE_READBUF") == "1":
    import numpy as np
    import robosuite.utils.binding_utils as bu

    _orig_read_pixels = bu.MjRenderContext.read_pixels
    _cache = {}
    _real_empty = np.empty

    def _read_pixels(self, width, height, depth=False, segmentation=False):
        key = (id(self), int(width), int(height))

        def cached_empty(shape, dtype=np.uint8, *a, **k):
            k2 = (key, tuple(shape), np.dtype(dtype).str)
            buf = _cache.get(k2)
            if buf is None:
                buf = _real_empty(shape, dtype=dtype)
                _cache[k2] = buf
            return buf

        bu.np.empty = cached_empty
        try:
            out = _orig_read_pixels(self, width, height, depth=depth, segmentation=segmentation)
        finally:
            bu.np.empty = _real_empty
        if isinstance(out, tuple):
            return tuple(o.copy() if isinstance(o, np.ndarray) else o for o in out)
        return out.copy() if isinstance(out, np.ndarray) else out

    bu.MjRenderContext.read_pixels = _read_pixels
    print("[reuse_readbuf] persistent readback buffers per render context", flush=True)
