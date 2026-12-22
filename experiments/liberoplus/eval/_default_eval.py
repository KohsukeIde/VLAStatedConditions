import _reuse_readbuf  # noqa: F401  (no-op unless LEROBOT_REUSE_READBUF=1)
import _gc_at_reset  # noqa: F401  (no-op unless LEROBOT_GC_AT_RESET=1)
import _instance_seed  # noqa: F401  (no-op unless LEROBOT_INSTANCE_SEED is set)
from lerobot.scripts.lerobot_eval import main
if __name__ == "__main__":
    # guard: worker subprocesses (forkserver) re-import this module and must not re-run the evaluation
    main()
