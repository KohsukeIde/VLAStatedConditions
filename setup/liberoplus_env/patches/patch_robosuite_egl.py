"""Make robosuite 1.4.0's off-screen renderer safe against stale-context finalization.

LIBERO resets with hard_reset=True, so every reset rebuilds the simulator and leaves the old
MjRenderContext to the cyclic garbage collector. Its __del__ ran GL deletes under whatever
context was current (the live one) and then called eglReleaseThread(), which unbinds the
thread's current context. The live renderer's next mjr_readPixels then aborted inside the
driver: exit 134 at a garbage-collection-dependent step, in roughly half of the jobs.

Two changes, both rendering-neutral:
  1. __del__ binds the stale context before freeing it and restores the previous binding.
  2. render() and read_pixels() re-bind their own context first.
Usage: python patch_robosuite_egl.py <path to robosuite/utils/binding_utils.py>
"""
import shutil
import sys

p = sys.argv[1]
src = open(p).read()
if "patched 2026-09-13" in src:
    print("already patched", p)
    sys.exit(0)
shutil.copy(p, p + ".orig")

old_del = """    def __del__(self):
        # free mujoco rendering context and GL rendering context
        self.con.free()
        self.gl_ctx.free()
"""
new_del = """    def __del__(self):
        # free mujoco rendering context and GL rendering context
        # (patched 2026-09-13) A stale context is usually finalized by the cyclic garbage
        # collector while another context is live. Free it under its own binding and restore
        # the previous binding; the unpatched code freed under the live context and then
        # released the thread's binding, which broke the live renderer's next pixel read.
        prev = None
        try:
            from robosuite.renderers.context import egl_context as _egl
            if isinstance(self.gl_ctx, _egl.EGLGLContext) and self.gl_ctx._context:
                prev = _egl.EGL.eglGetCurrentContext()
                if prev and prev.address == self.gl_ctx._context.address:
                    prev = None
                else:
                    self.gl_ctx.make_current()
        except Exception:
            prev = None
        self.con.free()
        self.gl_ctx.free()
        if prev:
            try:
                _egl.EGL.eglMakeCurrent(
                    _egl.EGL_DISPLAY, _egl.EGL.EGL_NO_SURFACE, _egl.EGL.EGL_NO_SURFACE, prev
                )
            except Exception:
                pass
"""
assert src.count(old_del) == 1, "del anchor"
src = src.replace(old_del, new_del)

old_render = """    def render(self, width, height, camera_id=None, segmentation=False):
        viewport = mujoco.MjrRect(0, 0, width, height)
"""
new_render = """    def render(self, width, height, camera_id=None, segmentation=False):
        # (patched 2026-09-13) re-bind this context; another context may have been freed since.
        if hasattr(self.gl_ctx, "make_current"):
            self.gl_ctx.make_current()
        viewport = mujoco.MjrRect(0, 0, width, height)
"""
assert src.count(old_render) == 1, "render anchor"
src = src.replace(old_render, new_render)

old_read = """    def read_pixels(self, width, height, depth=False, segmentation=False):
        viewport = mujoco.MjrRect(0, 0, width, height)
"""
new_read = """    def read_pixels(self, width, height, depth=False, segmentation=False):
        # (patched 2026-09-13) see render().
        if hasattr(self.gl_ctx, "make_current"):
            self.gl_ctx.make_current()
        viewport = mujoco.MjrRect(0, 0, width, height)
"""
assert src.count(old_read) == 1, "read anchor"
src = src.replace(old_read, new_read)
open(p, "w").write(src)
print("patched", p)
