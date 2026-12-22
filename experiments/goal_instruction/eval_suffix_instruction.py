import _reuse_readbuf  # noqa: F401  (no-op unless LEROBOT_REUSE_READBUF=1)
import _gc_at_reset  # noqa: F401  (no-op unless LEROBOT_GC_AT_RESET=1)
"""Score a policy on vanilla LIBERO with k neutral words appended to the correct instruction.

The instruction result so far lives inside one perturbation benchmark, where a task-construction
path put filename-derived text into the sentence the policy reads. A reader can answer that the
finding is a property of that benchmark's defect rather than of the policies. This arm removes that
answer: the instruction here is LIBERO's own, correct, unperturbed sentence, and the only change is
that k ordinary English words follow it.

The filler is the same fixed list the matched-length arm uses, so the two arms differ in what the
sentence starts from and not in what is appended: no objects, no spatial relations, no verbs of
manipulation, no digits, and none of the encoding vocabulary the repair looks for. The words are
chosen deterministically from the instruction's own hash, so a rerun reproduces the same sentence.

k is read from SUFFIX_WORDS. Sweeping it over a few values separates two readings of the earlier
result that a single arm cannot: whether any task-irrelevant text after the task sentence is enough,
or whether the cost grows with how much of it there is.
"""
import hashlib
import os

#: Identical to the matched-length arm's list, so the two arms append the same kind of word.
FILLER = ("meanwhile", "perhaps", "otherwise", "certainly", "usually", "rather", "somewhat",
          "eventually", "briefly", "apparently", "indeed", "thereby", "likewise", "moreover",
          "namely", "hence", "besides", "altogether", "instead", "presumably")

WORDS = int(os.environ.get("SUFFIX_WORDS", "0"))


def suffix(text, k=None):
    """The instruction with k filler words appended, deterministic in the instruction's own text."""
    k = WORDS if k is None else k
    base = (text or "").strip()
    if k <= 0 or not base:
        return base
    h = int(hashlib.sha256(base.encode("utf-8")).hexdigest()[:8], 16)
    return base + " " + " ".join(FILLER[(h + i) % len(FILLER)] for i in range(k))


def install():
    from lerobot.envs import libero as libero_env
    original = libero_env.LiberoEnv.__init__
    seen = {"suffixed": 0, "unchanged": 0}

    def patched(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raw = getattr(self, "task_description", "")
        new = suffix(raw)
        if new != raw:
            self.task_description = new
            seen["suffixed"] += 1
            if seen["suffixed"] == 1:
                print("SUFFIX_EXAMPLE k=%d %r -> %r" % (WORDS, raw, new), flush=True)
        else:
            seen["unchanged"] += 1

    libero_env.LiberoEnv.__init__ = patched
    print("SUFFIX_INSTALLED k=%d" % WORDS, flush=True)
    return seen


install()
from lerobot.scripts.lerobot_eval import main  # noqa: E402

if __name__ == "__main__":
    main()
