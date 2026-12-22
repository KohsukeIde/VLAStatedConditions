# Evaluation studies

See the [study map](../README.md#experiments) for paper locations and entry points.

## Analysis setup


Set `REPO` to this checkout and `WORK_ROOT` to a separate working directory. Paths below are examples to replace. Run the CPU setup once, from the repository root, using CPython 3.9.6 and the pinned dependencies of `reproduce/`. Use a new or empty `REPRODUCE_OUT`. The complete build prepares the isolated inputs and all dependent reports; the individual builder commands in the study folders can then be rerun in that tree. Those builders take no command-line arguments unless shown; the three positional report arguments used by other builders are recorded in `reproduce/config/builder_arguments.json`.

```bash
export REPO="$PWD"
export WORK_ROOT=/path/to/work
export REPRODUCE_OUT=/tmp/study-assets
python3.9 -m venv /tmp/paper-env
export CPU_PYTHON=/tmp/paper-env/bin/python
"$CPU_PYTHON" -m pip install -r "$REPO/reproduce/requirements.txt"
PYTHON="$CPU_PYTHON" bash "$REPO/reproduce/build_all.sh" "$REPRODUCE_OUT"
PYTHON="$CPU_PYTHON" bash "$REPO/reproduce/check.sh" "$REPRODUCE_OUT"
```

Released inputs live in `reproduce/records/`, with episode records in `reproduce/records/data/pinned/` and saved analyses in `reproduce/records/source_snapshots/`. Builders write into `REPRODUCE_OUT`, not the released records.

For GPU runs, follow [setup](../setup/README.md). State and adaptation commands require the activated LeRobot 0.5.2 environment and the hook in `setup/lerobot_state/patch_libero.py`. Standard LIBERO and LIBERO-Plus use `setup/liberoplus_env/setup_env.sh`; OFT also uses `setup/liberoplus_env/setup_oft_env.sh`. Export `LIBERO_VANILLA_ROOT`, `LIBERO_PLUS_ROOT` and `OPENVLA_OFT_ROOT` as printed by setup. Download checkpoints with `setup/checkpoints/fetch_checkpoints.sh`. Keep the CPU interpreter in `CPU_PYTHON` separate from the activated GPU environment. New state records go under `WORK_ROOT/outputs/eval/`, training under `WORK_ROOT/outputs/train/`, and instruction/execution records under `WORK_ROOT/results/`.
