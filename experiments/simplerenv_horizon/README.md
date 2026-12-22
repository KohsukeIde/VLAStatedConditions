# SimplerEnv execution horizon

Section 4.3 and Appendix D.

Commands run from the repository root unless they `cd` first; `REPO` is this checkout and `WORK_ROOT` the working directory (see [setup](../../setup/README.md)).

**Prerequisites.** Linux x86-64, an NVIDIA GPU with a Vulkan-capable driver (SAPIEN renders through Vulkan), `git`, `patch`, `curl`, [`uv`](https://docs.astral.sh/uv/) (or Python 3.10 and 3.11 interpreters, named by `PYTHON310` and `PYTHON311`), about 25 GB of disk, and network access for the setup step only.

```bash
export WORK_ROOT=/path/to/simplerenv HF_HOME=/path/to/hf_cache
bash experiments/simplerenv_horizon/setup_harness.sh
source "$WORK_ROOT/simplerenv_env.sh"
export OUTPUT_ROOT=/path/to/output
DRY_RUN=1 bash experiments/simplerenv_horizon/run_horizon_sweep.sh     # the nine cells and their commands
bash experiments/simplerenv_horizon/run_horizon_sweep.sh
python experiments/simplerenv_horizon/aggregate_horizon.py --output-root "$OUTPUT_ROOT" -o horizon.json --summary
```

`setup_harness.sh` clones the Ai2 vla-evaluation-harness at v0.5.0 (`4aeb4369`), ManiSkill2_real2sim at `ef7a4d4f` and SimplerEnv at `06accaca`; builds a Python 3.10 environment with SAPIEN 2.2.2 (through ManiSkill2_real2sim), SimplerEnv and the harness, with numpy 1.24.4 installed last so that it wins; makes a second ManiSkill2_real2sim tree with the harness's X-VLA patches (absolute end-effector controller, Bridge-aligned sink camera) and verifies with that environment's python that the patched tree registers the X-VLA controller and the stock tree does not; builds the two Python 3.11 policy-server venvs (X-VLA with transformers 4.51.3; DB-CogACT with dexbotic `42f72859`); and fetches every Hugging Face repository the servers load: `2toINF/X-VLA-WidowX` (revision `8d7ea1aa`), `2toINF/X-VLA-Google-Robot`, `Dexmal/simpler-db-cogact`, and the `Qwen/Qwen2.5-7B` config and tokenizer files and `openai/clip-vit-large-patch14-336` that the DB-CogACT checkpoint names. Every step is skipped when its result already exists, so the script can be rerun. It writes the variables the sweep needs to `$WORK_ROOT/simplerenv_env.sh`.

`run_horizon_sweep.sh` runs nine cells, each 24 episodes per task with the harness's own success rule: X-VLA on the four WidowX Bridge tasks at 5, 10 and 30 executed actions (its shipped value is 30), X-VLA on the six Google Robot visual-matching tasks at 5, 10 and 30 (shipped 10), and DB-CogACT on the four WidowX tasks at 1, 5 and 10 (shipped 5). The number of executed actions is the policy server's `--args.chunk_size`; every other server argument is the harness model-server config's. Before each cell the script checks that the intended simulator tree loads (the X-VLA patches change the eggplant task's camera and must not be used for other policies), starts the policy server, waits for its health endpoint, then runs `vla-eval run --no-docker` with the simulator environment. Variables: `HARNESS_ROOT`, `SIM_ENV_PYTHON`, `MS2R2S_XVLA`, `MS2R2S_STOCK`, `VENV_XVLA`, `VENV_DBCOGACT` (from `simplerenv_env.sh`), `OUTPUT_ROOT` (required), `HF_HOME`, `CUDA_VISIBLE_DEVICES`, `VK_ICD_FILENAMES`/`VK_DRIVER_FILES` (set to the NVIDIA ICD when unset and `/usr/share/vulkan/icd.d/nvidia_icd.json` or `/etc/vulkan/icd.d/nvidia_icd.json` exists), `XDG_RUNTIME_DIR` (default `$OUTPUT_ROOT/runtime`), `PORT_BASE`, `SEED`, `ONLY` (a subset of cell tags such as `xvla_wx_wx_c5`), `DRY_RUN`. Output: `$OUTPUT_ROOT/results/<policy>_<bench>_c<chunk>/SimplerEnvBenchmark_<task>_aggregate.json` per task (the harness's own per-task files with every episode) and `$OUTPUT_ROOT/logs/<cell>/{model_server,benchmark}.log`. A cell whose results directory holds every task's aggregate file is skipped, so the sweep can be rerun after an interruption; if SAPIEN hangs at start on a host, stop the sweep and rerun it.

`aggregate_horizon.py` writes one record per cell and task (`policy`, `bench`, `chunk`, `task`, `n`, `successes`, `success`; 42 records) and `--summary` prints the mean over tasks per configuration in percent, the SimplerEnv table of Appendix D: DB-CogACT on WidowX 8.3 / 42.7 / 45.8 at 1 / 5 / 10 executed actions, X-VLA on Google Robot 44.4 / 51.4 / 48.6 at 5 / 10 / 30, X-VLA on WidowX 0.0 / 30.2 / 93.7 at 5 / 10 / 30.

For the CPU commands below, first complete the [analysis setup](../README.md#analysis-setup). GPU commands run in `WORK_ROOT`.

## Paired intervals

See the [paired suffix and horizon analysis](../standard_libero/README.md#paired-suffix-and-horizon-intervals) for the CPU command and sampling units. Simulated duration is h/5 seconds on WidowX and h/3 on Google Robot.
