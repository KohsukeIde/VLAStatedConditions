import _reuse_readbuf  # noqa: F401  (no-op unless LEROBOT_REUSE_READBUF=1)
import _gc_at_reset  # noqa: F401  (no-op unless LEROBOT_GC_AT_RESET=1)
"""Score a policy with the instruction repaired and then padded back to its original length.

The repaired arm removes the filename-derived metadata from the instruction, and for the two
SmolVLA variants that is worth tens of points. Two explanations fit that: the policy is hurt by the
extra tokens themselves, whatever they say, or it is hurt by what the metadata says. This arm
separates them. It takes the repaired sentence and appends as many filler words as the repair
removed, drawn from a fixed list of ordinary English words that carry no task content, no digits,
and none of the encoding vocabulary. Comparing this arm with the repaired arm measures length alone;
comparing it with the original arm measures the metadata content at matched length.

The repair itself is imported from the arm that produced the shipped numbers, so the two arms cannot
drift apart. The filler is deterministic in the instance's own text, so a rerun reproduces it.
"""
import hashlib

from eval_clean_instruction import clean  # the metadata-based repair of 2026-09-15

#: Ordinary words with no task content: not objects, not spatial relations, not verbs of
#: manipulation, no digits, and none of the encoding vocabulary the repair looks for.
FILLER = ("meanwhile", "perhaps", "otherwise", "certainly", "usually", "rather", "somewhat",
          "eventually", "briefly", "apparently", "indeed", "thereby", "likewise", "moreover",
          "namely", "hence", "besides", "altogether", "instead", "presumably")


def pad(text):
    """Repaired instruction followed by as many filler words as the repair removed."""
    fixed = clean(text)
    removed = len(text.split()) - len(fixed.split())
    if removed <= 0:
        return fixed
    h = int(hashlib.sha256(fixed.encode("utf-8")).hexdigest()[:8], 16)
    words = [FILLER[(h + i) % len(FILLER)] for i in range(removed)]
    return (fixed + " " + " ".join(words)).strip()


def install():
    from lerobot.envs import libero as libero_env
    original = libero_env.LiberoEnv.__init__
    seen = {"padded": 0, "unchanged": 0}

    def patched(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raw = getattr(self, "task_description", "")
        fixed = pad(raw)
        if fixed != raw:
            seen["padded"] += 1
            if seen["padded"] <= 5:
                print("INSTRUCTION_PADDED %r -> %r" % (raw, fixed), flush=True)
        else:
            seen["unchanged"] += 1
        self.task_description = fixed

    libero_env.LiberoEnv.__init__ = patched
    print("instruction padding installed", flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        cases = [
            "pick up the bbq sauce and place it in the basket view 54 15 100 0 0 initstate 0",
            "pick up the alphabet soup and place it in the basket",
        ]
        for c in cases:
            f, p = clean(c), pad(c)
            assert len(p.split()) == len(c.split()) or f == c, (c, p)
            assert p.startswith(f), (f, p)
            print("ORIG   %r\nCLEAN  %r\nPADDED %r  (tokens %d -> %d -> %d)\n"
                  % (c, f, p, len(c.split()), len(f.split()), len(p.split())))
        print("SELFTEST_PASS")
        sys.exit(0)
    install()
    from lerobot.scripts.lerobot_eval import main  # noqa: E402
    main()
