import _reuse_readbuf  # noqa: F401  (no-op unless LEROBOT_REUSE_READBUF=1)
import _gc_at_reset  # noqa: F401  (no-op unless LEROBOT_GC_AT_RESET=1)
import _instance_seed  # noqa: F401  (no-op unless LEROBOT_INSTANCE_SEED is set)
"""Score a policy with the instruction repaired, to measure a confound in the benchmark itself.

LIBERO-Plus derives each task's language from its BDDL filename, and the filename is where the
perturbation is encoded. The result is that 2,166 of the 2,518 perturbed instances hand the policy
an instruction with the encoding appended as ordinary words:

    "pick up the bbq sauce and place it in the basket view 54 15 100 0 0 initstate 0"

The policies were trained on the clean sentence. Whatever they lose on that trailing noise is a
language-distribution shift, not the camera or lighting perturbation the benchmark claims to be
measuring, and it is charged to the policy either way.

This runs the ordinary evaluation with one change: the instruction is truncated back to the sentence
the unperturbed task uses. Nothing else moves, so the difference between the two runs is the size of
the confound.
"""
import os
import re
import sys

#: An instruction ends at the task sentence; everything after it is filename encoding. The canonical
#: sentence always ends with the placement target, so cut at the first token that begins the
#: encoding vocabulary.
ENCODING_HEAD = re.compile(
    r"\s+(view|initstate|noise|level\d+|sample\d+|table|tb|light|add|language)\b.*$",
    re.IGNORECASE)


_LANG_PATH = os.environ.get(
    "LIBERO_PLUS_LANGUAGE_INSTRUCTIONS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "language_instructions.txt"))
_LANG = None


def _language_set():
    global _LANG
    if _LANG is None:
        with open(_LANG_PATH) as h:
            _LANG = {l.strip() for l in h if l.strip()}
    return _LANG


def clean(text):
    """Instruction with the perturbation encoding removed, unchanged if it carries none.

    Rewritten-language instructions (the language perturbation family) are returned unchanged:
    they are not filename-derived, and ordinary words in them (add, table, light) match the
    encoding keywords. Metadata-based since the language-perturbation family was identified; before
    that, 53 of them were truncated.
    """
    if text.strip() in _language_set():
        return text.strip()
    return ENCODING_HEAD.sub("", text).strip()


def install():
    from lerobot.envs import libero as libero_env
    original = libero_env.LiberoEnv.__init__

    def patched(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raw = getattr(self, "task_description", "")
        fixed = clean(raw)
        if fixed != raw:
            print("INSTRUCTION_REPAIRED %r -> %r" % (raw, fixed), flush=True)
        self.task_description = fixed

    libero_env.LiberoEnv.__init__ = patched
    print("instruction repair installed", flush=True)


if __name__ == "__main__":
    install()
    from lerobot.scripts.lerobot_eval import main
    sys.argv = [sys.argv[0]] + sys.argv[1:]
    main()
