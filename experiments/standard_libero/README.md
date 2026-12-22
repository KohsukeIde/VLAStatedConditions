# Neutral-word suffix and standard-LIBERO execution horizon

Sections 4.2 and 4.3, Appendices C and D.

Commands run from the repository root unless they `cd` first; `REPO` is this checkout and `WORK_ROOT` the working directory (see [setup](../../setup/README.md)).

**Environment.** The LeRobot 0.6.0 environment of `setup/liberoplus_env/setup_env.sh <root>` (activate `<root>/venvLP`), the LIBERO checkout the same script clones (it prints `LIBERO_VANILLA_ROOT`), the eight LIBERO checkpoints under `$WORK_ROOT/ckpts/` from `setup/checkpoints/fetch_checkpoints.sh`, and one or more NVIDIA GPUs with EGL. Nothing is forced offline; set `HF_HOME` or `HF_HUB_OFFLINE` yourself if you want a fixed cache. `WORK_ROOT` is any writable directory; it receives `results/`, `outputs/logs/` and `libero_config/` (the LIBERO `config.yaml` that `run_libero_eval.sh` writes from `LIBERO_VANILLA_ROOT`, so LIBERO never prompts on stdin).

**Run.** Each cell is one model, one suite, one task and one arm, evaluated on the task's 50 initial states in order (seed 0). The driver runs one cell per visible GPU (`CUDA_VISIBLE_DEVICES` selects them, `NUM_GPUS` caps the count), skips every cell whose `pinned_episodes.final.json` already exists, and with `--dry-run` prints every selected cell with its status and exact command.

```bash
source <root>/venvLP/bin/activate
export WORK_ROOT=/path/to/work LIBERO_VANILLA_ROOT=<root>/third_party/LIBERO-vanilla
cd experiments/standard_libero
BLOCKS="1 2 4" python run_pinned.py --dry-run   # 1,040 execution-horizon cells and their commands
BLOCKS="1 2 4" python run_pinned.py             # execution horizons
BLOCKS=3 python run_pinned.py                   # suffix test, 320 cells
```

Blocks 1, 2 and 4 are the execution-horizon sweep: π0, π0.5, SmolVLA, SmolVLA+, EVO-1 and X-VLA at their shipped horizon and at 10 (block 1) and at 5 and 25 (block 2) executed actions on all four suites, plus MolmoAct2 and VLA-JEPA at their shipped horizon (block 4). Block 3 is the suffix test: all eight models on LIBERO-Object with 0, 2, 8 or 32 neutral words appended to the instruction (`eval_suffix_instruction.py` holds the word list; `eval_pinned.py` applies it). `TASKS="0 1"` and `CELL_FILTER="pi05 libero_object"` restrict a run. One cell writes `results/eval/libero/<suite>/<model>[_h<h>]/<arm>/chunk_<t>_<t>/` with `pinned_episodes.attempt-<id>.jsonl` (one record per episode: pinned state, success, steps, the instruction the policy saw), `pinned_config.attempt-<id>.json` (checkpoint, horizon, control mode and the hashes of the benchmark files used) and `eval_info.json`. The shared route `run_libero_eval.sh` lists every variable in its header; `DRY_RUN=1` makes it print the resolved evaluation command.

**Analyze.**

```bash
bash run_analysis.sh --out-dir "$WORK_ROOT/analysis" --root "$WORK_ROOT"      # or --blocks "1 2 4"
```

`run_analysis.sh` validates every cell (`pinned_aggregate.py`: 50 states in order, pins, success and step bookkeeping, configuration record, agreement with `eval_info.json`), writes `episodes.jsonl` (68,000 lines when all four blocks are complete) and computes, into the output directory: `endpoint_rates.json`, the success rate of every model, suite and horizon (the executed-actions table of Appendix D and the default/h=10 endpoints); `suffix_rates.json`, the success rate of every model and k on LIBERO-Object with its change from k=0 (the suffix table of Appendix C); `paired_default_vs_h10.json`, `paired_default_vs_h5_h25.json` and `paired_k0_vs_k.json`, the paired 95% intervals the text quotes (`analysis/paired_intervals.py`: percentile bootstrap over initial states within tasks, 10,000 replicates, seed 20260924); and `horizon_endpoint_numbers.tex` with `horizon_reversals_paired.json`, the count of model pairs whose order changes between the shipped horizon and h=10 (`analysis/build_horizon_endpoint_counts.py`, 2,000 paired draws, seed 20260925). Incomplete arms are listed on stderr and left out. `--episodes FILE` runs the same analysis from an episodes file instead of a run directory; `--exceptions FILE` names recorded missing outcomes (an aborted episode is a missing outcome, not a failure; such an arm carries its rate over the evaluated episodes and bounds over the missing ones). Expected values for a complete run: π0.5 on LIBERO-Object 83.2 at its shipped 50 actions and 99.4 at 10; SmolVLA+ on LIBERO-Object 87.4 at k=0 and 11.4 at k=2.

For the CPU commands below, first complete the [analysis setup](../README.md#analysis-setup). GPU commands run in `WORK_ROOT`.

## Random appended words

Eight models were evaluated on standard LIBERO-Object with two random words appended, using three paired draws from the released 200-word vocabulary (Appendix C.4). The ten-model seeded replication is documented in [seeded replication](../liberoplus/README.md#ten-model-seeded-replication).

**CPU: rebuild from released records.** After the [common setup](../README.md#analysis-setup), run:
```bash
"$CPU_PYTHON" "$REPO/reproduce/scripts/rebuild_instruction_reports.py"
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_app_instruction_extra.py"
```

**GPU: rerun evaluations.** Use LeRobot 0.6.0 and the committed vocabulary. Block 3 supplies the unmodified and fixed-word controls; block 5 supplies the randomized arms.

```bash
cd "$WORK_ROOT"
source "$WORK_ROOT/venvLP/bin/activate"
BLOCKS=3 python "$REPO/experiments/standard_libero/run_pinned.py"
BLOCKS=5 python "$REPO/experiments/standard_libero/run_pinned.py"
python "$REPO/experiments/standard_libero/analysis/random_words.py" \
  --root "$WORK_ROOT" --out-dir "$WORK_ROOT/analysis_random_words"
```


## The h=50 default

The existing standard-LIBERO execution sweep compares shipped horizons with h=5, 10 and 25. Section 4.3 contrasts the five default-h=50 models with X-VLA; Appendix D supplies the horizon tables.

**CPU: rebuild from released records.** After the [common setup](../README.md#analysis-setup), run:
```bash
"$CPU_PYTHON" "$REPO/reproduce/scripts/import_horizon_curve.py" \
  "$REPRODUCE_OUT/data/pinned/B2_aggregate_e0_format.json"
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_app_horizon_libero.py"
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_horizon_endpoint_counts.py"
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_horizon_short_numbers.py"
```

**GPU: rerun the existing execution sweep.** These are the [standard-LIBERO commands](../../experiments/standard_libero/README.md), with the blocks restricted to execution.

```bash
cd "$WORK_ROOT"
source "$WORK_ROOT/venvLP/bin/activate"
BLOCKS="1 2 4" python "$REPO/experiments/standard_libero/run_pinned.py"
bash "$REPO/experiments/standard_libero/run_analysis.sh" \
  --out-dir "$WORK_ROOT/analysis_execution" --root "$WORK_ROOT" --blocks "1 2 4"
```

The SimplerEnv contrast uses the existing [SimplerEnv execution sweep](../../experiments/simplerenv_horizon/README.md), including its environment setup and aggregation commands.

For the CPU commands below, first complete the [analysis setup](../README.md#analysis-setup). GPU commands run in `WORK_ROOT`.

## Paired suffix and horizon intervals

The paired bootstrap resamples initial states within each LIBERO task or episodes within each SimplerEnv task, keeping settings paired. It uses 10,000 draws and percentile 95% intervals. Changes are relative to zero appended words, the default LIBERO horizon, or each SimplerEnv configuration's best tested horizon. Appendix A.2 describes sampling units and interval families.

```bash
"$CPU_PYTHON" "$REPO/experiments/standard_libero/analysis/build_suffix_horizon_intervals.py" "$REPO/reproduce/records/data/pinned" "$WORK_ROOT/horizon_intervals.json"
```

Horizons correspond to h/20 seconds on LIBERO, h/5 on WidowX and h/3 on Google Robot. Section 6 distinguishes margin changes from ordering reversals; reference-selected margins are covered by the [state analysis](../states/README.md#reference-selection-as-a-comparison-criterion). Section 5 compares the procedure with prior evaluation studies.

For the CPU commands below, first complete the [analysis setup](../README.md#analysis-setup). GPU commands run in `WORK_ROOT`.

## Random-word protocol details


Eight models, LIBERO-Object, ten tasks, 50 pinned states per task, seed 0,
checkpoint-shipped horizons. Arms `rw2d1`, `rw2d2`, `rw2d3` each append two
distinct words. Each draw uses a private Python RNG seeded by the full SHA256
integer of compact JSON `[draw, suite, task, episode]`. Model identity is absent
so every model receives the same words for a paired state. This does not consume
the policy's RNG. The task instruction is updated before each seeded reset;
unseeded success resets leave the episode instruction alone.

The committed 200-word vocabulary interleaves ordinary adjectives, abstract nouns
and adverbs. Its generator conservatively excludes tokens from all repository
source/data/document text (including gzip data and underscore-separated task names),
plus explicit forbidden object/color/spatial/manipulation/number terms. The candidate list, vocabulary output, recorded outputs and public README header
(author metadata and badges) are excluded from this scan. The scientific prose remains included.
The vocabulary is fixed before evaluation; regenerating it after changing repository
text can change word assignments. Episode records retain all existing fields and add
`words`, `draw`, and `k`; `instruction` and `task_seen_by_preprocessor` record the
actual delivered text, and `suffix_words` remains the integer 2.

```bash
cd "$WORK_ROOT"
source "$WORK_ROOT/venvLP/bin/activate"
python "$REPO/experiments/standard_libero/make_random_word_vocab.py"
BLOCKS=5 python "$REPO/experiments/standard_libero/run_pinned.py" --dry-run
BLOCKS=5 python "$REPO/experiments/standard_libero/run_pinned.py"
# Only if the existing block-3 controls have not been run (completed cells skip):
BLOCKS=3 python "$REPO/experiments/standard_libero/run_pinned.py"
python "$REPO/experiments/standard_libero/analysis/random_words.py" \
  --root "$WORK_ROOT" --out-dir "$WORK_ROOT/analysis_random_words"
```

Block 5 lists **240 cells**, **1,500 new episodes/model**, **12,000 total**.
It writes the existing pinned attempt/config/final-pointer schema under
`results/eval/libero/libero_object/<model>/rw2d<draw>/chunk_<task>_<task>/`.
No k=0 cell is duplicated. Analysis reads 500 k=0 episodes/model from block 3's
`pinsfx0` and 500 fixed-cycle k=2 episodes/model from `pinsfx2`, alongside block 5.
It requires complete validated records and the original checkpoint/benchmark/source
assets used by the existing pinned metadata validator.

`random_words.json` and `random_words.txt` report baseline, fixed k=2, each random
draw, and the three-draw mean: success percentages, changes in percentage points,
and 95% percentile paired bootstrap intervals. The 10,000 resamples (seed 20260924)
resample 50 states within each fixed task. All random draws remain together for
any sampled state; pooled uncertainty is over states, not over three suffix draws.
JSON also includes success-rate intervals. The baseline change and its interval are zero.
