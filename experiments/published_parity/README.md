# Published-value parity

Appendix D.

Commands run from the repository root unless they `cd` first; `REPO` is this checkout and `WORK_ROOT` the working directory (see [setup](../../setup/README.md)).

The parity check of Appendix D evaluates π0.5 at ten executed actions with LeRobot's own LIBERO loop, which produced the published LeRobot results. That loop advances to the next initial state after every success (so the states it evaluates depend on the outcomes) and runs all ten tasks of a suite in one process; every other standard-LIBERO number in the paper comes from the fixed-order loop of the [standard-LIBERO sweep](../standard_libero/README.md).

```bash
cd experiments/published_parity/pi05_lerobot
WORK_ROOT=... LIBERO_VANILLA_ROOT=... bash run_published_parity.sh    # DRY_RUN=1 prints the four commands
python summarize_parity.py --root "$WORK_ROOT" > parity.json
```

Same environment and checkpoint (`$WORK_ROOT/ckpts/pi05`) as the [standard-LIBERO sweep](../standard_libero/README.md), that is, LeRobot 0.6.0. The values reported in Appendix D were recorded earlier in the study with LeRobot 0.5.2, the version the appendix names (the LeRobot 0.5.2 environment of [setup](../../setup/README.md)). Variables: `WORK_ROOT`, `LIBERO_VANILLA_ROOT` (required); `LIBEROPLUS_EVAL` (the directory of `_default_eval.py`, default `experiments/liberoplus/eval`); `HORIZON` (default 10); `SUITES` (default all four); `CUDA_VISIBLE_DEVICES` and `MUJOCO_EGL_DEVICE_ID` (default 0; the suites run one after another); `HF_HOME`, `HF_HUB_OFFLINE`, `LIBERO_CONFIG_PATH`, `PYTHON` pass through to `run_libero_eval.sh`. Output: `results/eval/libero/<suite>/pi05_h10/shipped/chunk_0_9/eval_info.json` per suite (500 episodes); a suite whose file exists is skipped. `summarize_parity.py` prints one row per suite with `n` and `success_pct`, the values compared in Appendix D with LeRobot's documented 99.0 / 97.0 / 98.0 / 96.0 (Object, Spatial, Goal, Long) and with the fixed-order h=10 endpoints of `endpoint_rates.json`.

OpenVLA-OFT is compared with its published results using openvla-oft's own `run_libero_eval.py` on LIBERO, 50 trials per task (500 episodes per suite), seed 7, in `venvOFT`:

```bash
for s in libero_spatial libero_object libero_goal libero_10; do
  WORK_ROOT=... LIBERO_VANILLA_ROOT=... OPENVLA_OFT_ROOT=... SUITE=$s bash experiments/published_parity/run_oft_vanilla.sh
done
```

The checkpoint defaults to `$WORK_ROOT/ckpts/openvla_oft_libero_<suite>`; the per-task and suite success rates are in `$WORK_ROOT/results/eval_oft/vanilla/<suite>/oft/EVAL-*.txt`.
