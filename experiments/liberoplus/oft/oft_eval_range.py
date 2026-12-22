"""Run the published OpenVLA-OFT evaluation on a RANGE of suite tasks, optionally with the
instruction repaired, without touching the upstream script.

The upstream loop is `for task_id in range(task_suite.n_tasks)`. On LIBERO-Plus a suite holds
~2,500 perturbed instances, far more than one job can finish, so this wraps the benchmark lookup
to hand the script a proxy suite that exposes only [FIRST, LAST]. The repair is the same one used on
the LeRobot route: the trailing perturbation encoding is cut from `task.language`. Everything else
is the upstream code, byte for byte.
"""
import os, re, sys
import json
# The OFT environment has vanilla LIBERO installed as a package, which shadows PYTHONPATH. Put the
# requested tree (LIBERO_TREE_PATH) first explicitly and drop anything already imported under that name.
_tree = os.environ.get("LIBERO_TREE_PATH")
if _tree:
    # Bind the top-level package to this tree by file, which beats editable-install finders and
    # anything else on the path; every libero.* import then resolves inside the tree.
    import importlib.util
    for _m in [m for m in sys.modules if m == "libero" or m.startswith("libero.")]:
        del sys.modules[_m]
    # The fork's top-level `libero/` carries no __init__.py (a namespace package), and a regular
    # package of the same name in site-packages beats a namespace package whatever the path order.
    # Bind the name to the tree explicitly.
    _spec = importlib.util.spec_from_loader("libero", loader=None, is_package=True)
    _spec.submodule_search_locations = [os.path.join(_tree, "libero")]
    _pkg = importlib.util.module_from_spec(_spec); _pkg.__path__ = [os.path.join(_tree, "libero")]
    sys.modules["libero"] = _pkg
    sys.path.insert(0, _tree)
FIRST = int(os.environ.get("FIRST", "0")); LAST = int(os.environ["LAST"]) if os.environ.get("LAST") else 10**9
REPAIR = os.environ.get("CONDITION", "shipped") == "repaired"
_LANG_PATH = os.environ.get(
    "LIBERO_PLUS_LANGUAGE_INSTRUCTIONS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "language_instructions.txt"))
_LANG_SET = {l.strip() for l in open(_LANG_PATH) if l.strip()}
ENC = re.compile(r"\s+(view|initstate|noise|level\d+|sample\d+|table|tb|light|add|language)\b.*$", re.IGNORECASE)

from libero.libero import benchmark as _bm
_orig_dict = _bm.get_benchmark_dict

class _Proxy:
    def __init__(self, suite):
        self._s = suite; self._ids = list(range(FIRST, min(LAST, suite.n_tasks - 1) + 1)); self.n_tasks = len(self._ids)
        if os.environ.get("PAIREDRNG_OFT_SEED"):
            self._ids = json.loads(os.environ["IDS_JSON"])
            if (not self._ids or len(set(self._ids)) != len(self._ids) or
                    any(type(i) is not int or not 0 <= i < suite.n_tasks for i in self._ids)):
                raise ValueError("invalid paired OFT instance ids")
            self.n_tasks = len(self._ids)
        self.name = getattr(suite, "name", "")
    def get_task(self, i):
        t = self._s.get_task(self._ids[i])
        if REPAIR:
            fixed = t.language.strip() if t.language.strip() in _LANG_SET else ENC.sub("", t.language).strip()
            if fixed != t.language:
                print("INSTRUCTION_REPAIRED %r -> %r" % (t.language, fixed), flush=True)
                t = t._replace(language=fixed) if hasattr(t, "_replace") else (setattr(t, "language", fixed) or t)
        return t
    def get_task_init_states(self, i): return self._s.get_task_init_states(self._ids[i])
    def __getattr__(self, k): return getattr(self._s, k)

def _patched():
    d = _orig_dict()
    return {k: (lambda cls=v: _Proxy(cls())) for k, v in d.items()}
_bm.get_benchmark_dict = _patched
import libero.libero.benchmark as _bm2; _bm2.get_benchmark_dict = _patched

sys.path.insert(0, os.path.abspath("."))
from experiments.robot.libero import run_libero_eval as R
R.benchmark.get_benchmark_dict = _patched
print("OFT_RANGE first=%d last=%d repair=%s" % (FIRST, LAST, REPAIR), flush=True)
if os.environ.get("PAIREDRNG_OFT_SEED"):
    from pairedrng_hook import install
    publish = install(R, int(os.environ["PAIREDRNG_OFT_SEED"]), os.environ["PAIREDRNG_OFT_OUT"])
    R.eval_libero()
    publish(json.loads(os.environ["IDS_JSON"]))
else:
    R.eval_libero()
