# LIBERO-Plus instruction studies

Section 4.2 and Appendix C.

Commands run from the repository root unless they `cd` first; `REPO` is this checkout and `WORK_ROOT` the working directory (see [setup](../../setup/README.md)).

LIBERO-Plus builds each instruction from the task file name, so most instructions carry the perturbation parameters as trailing words. Every model is scored on each of the 10,030 perturbation instances under the original instruction and under the repaired instruction, which removes these parameters (the rewritten-language family, listed in `experiments/liberoplus/eval/language_instructions.txt`, is left as is). These runs feed Section 4.2 and Appendix C: the instruction matrix and its numbers, the bootstrap intervals, the margins between models, the base-task resampling check, the residuals, the length-matched control and the seeded replication.

**Environment.** `bash setup/liberoplus_env/setup_env.sh <root>` builds `<root>/venvLP` (see [setup](../../setup/README.md)) and prints the variables to export:

```bash
source <root>/venvLP/bin/activate
export WORK_ROOT=<root> LIBERO_PLUS_ROOT=<root>/third_party/LIBERO-plus LIBERO_VANILLA_ROOT=<root>/third_party/LIBERO-vanilla
bash setup/checkpoints/fetch_checkpoints.sh      # ckpts/<label> under WORK_ROOT
huggingface-cli login                            # pi0 and pi0.5 load the gated PaliGemma tokenizer in this environment
```

For OpenVLA-OFT and OpenVLA-OFT+, `bash setup/liberoplus_env/setup_oft_env.sh <root>` builds `<root>/venvOFT` (openvla-oft at `e4287e94541f459edc4feabc4e181f537cd569a8`, Python 3.10, the LIBERO checkout installed editable) and prints `OPENVLA_OFT_ROOT`.

**Run.** Each launcher enumerates the cells without output and runs them over the visible GPUs (`NUM_GPUS`, default all; slot *i* uses GPU *i*); rerun it until nothing is left. `DRY_RUN=1` prints the exact commands.

```bash
# LeRobot models: 8 models x 4 suites x {original, repaired}, chunks of 64 instances, one episode per instance, seed 0
bash experiments/liberoplus/matrix/run_matrix.sh
# the same at ten executed actions for the four models the paper reports at h=10
for p in pi0 pi05 smolvla smolvla_plus; do bash experiments/liberoplus/matrix/run_matrix.sh $p 10; done
# OpenVLA-OFT (label oft, one checkpoint per suite) and OpenVLA-OFT+ (label oftplus_sii), chunks of 16, seed 7, in venvOFT
for s in libero_object libero_spatial libero_goal libero_10; do
  bash experiments/liberoplus/oft/run_oft_plus_matrix.sh oft $s
  bash experiments/liberoplus/oft/run_oft_plus_matrix.sh oftplus_sii $s
done
```

`experiments/liberoplus/matrix/policies.txt` lists the LeRobot models (label, checkpoint directory relative to `WORK_ROOT`, camera-key map). X-VLA runs with `--env.control_mode=absolute`; the SmolVLA models and MolmoAct2 use the camera-key maps in `eval/rename_maps.json`. Outputs: `$WORK_ROOT/results/eval/libero_plus/<suite>/<model>[_h10]/<shipped|repaired>/chunk_<a>_<b>/eval_info.json`, and for the OpenVLA-OFT route `$WORK_ROOT/results/eval_oft/plus/<suite>/<label>/<condition>/chunk_<a>_<b>/EVAL-*.txt` with the process logs in `$WORK_ROOT/outputs/logs/`.

The legacy seeded analyzer requires pi0, pi05, SmolVLA and SmolVLA+ at default horizons and h=10. The length-matched control uses the SmolVLA pair. Both use a fixed subset of 100 instances per suite with three replicate seeds (101, 202, 303) and per-instance seeding:

```bash
python3 experiments/liberoplus/fold/label_suite.py --out-dir $WORK_ROOT/results
python3 experiments/liberoplus/pairedrng/pairedrng_setup.py --labels-dir $WORK_ROOT/results    # pairedrng_ids_<suite>.json
bash experiments/liberoplus/padded/run_padded.sh
```

The original and repaired arms of the subset run through `eval/run_eval.sh` with `IDS_JSON`, `OUT_ROOT=pairedrng` and `CHUNK_TAG=sel100`; `run_padded.sh` runs the padded arm, which appends as many neutral words as the repair removed.

**Analyze.**

```bash
bash experiments/liberoplus/run_analysis.sh --work-root "$WORK_ROOT" --out "$WORK_ROOT/analysis_liberoplus"
```

The driver labels the suites (`fold/label_suite.py`), folds the LeRobot cells into one table per suite (`fold/build_eval_table.py`), adds the OpenVLA-OFT columns from the process logs (`fold/refold_oft_logs.py extract` and `fold --write`: each outcome is attached to its instance by the instruction its process recorded), prints the repair census, and writes: `paired_counts.csv` and `instruction_effects.json` (paired n, successes, gained, lost and exact McNemar p per model and suite), `instruction_matrix.tex` and `instruction_matrix_numbers.tex` (the instruction matrix of Section 4.2, e.g. `InstrSmolPlusMax` 51.7 and `InstrOtherMax` 8.2), `instruction_intervals.tex`/`.json` and `instruction_interval_numbers.tex` (paired percentile bootstraps over instances and over base tasks, 10,000 draws), `ordering_map.json` (margins between models under both instructions with bootstrap intervals over instances, 2,000 draws), `cluster_sensitivity.json`/`.tex` (the same contrasts with the base task as the resampling unit), `instruction_residuals.json` and `instruction_residual_numbers.tex` (the residuals for all ten models, the shared five and without the SmolVLA pair, with the logit-scale check), and, when the subset cells exist, `pairedrng_analysis.md` and `padded_analysis.md`. `run_analysis.sh --tables-dir DIR --labels-dir DIR --out OUT` analyses existing tables.

For the CPU commands below, first complete the [analysis setup](../README.md#analysis-setup). GPU commands run in `WORK_ROOT`.

## Ten-model seeded replication

The seeded LIBERO-Plus replication covers all ten models at shipped horizons, with seeds 101, 202 and 303 and a fixed 100-instance roster per suite (Appendix C.6). Human-demonstration adaptation is in [human demonstrations](../adaptation/README.md#human-demonstration-adaptation).

**CPU: rebuild from released records.** After the [common setup](../README.md#analysis-setup), run:
```bash
"$CPU_PYTHON" "$REPO/reproduce/scripts/rebuild_instruction_reports.py"
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_app_instruction_extra.py"
```

**GPU: rerun all ten models.** Install both LeRobot 0.6.0 and OFT environments. The worklist selects each model's route. The following executes all 960 jobs sequentially on GPU 0.

```bash
cd "$WORK_ROOT"
"$WORK_ROOT/venvLP/bin/python" "$REPO/experiments/liberoplus/fold/label_suite.py" \
  --out-dir "$WORK_ROOT/results"
python3 "$REPO/experiments/liberoplus/pairedrng/pairedrng_setup.py" \
  --labels-dir "$WORK_ROOT/results"
export PAIREDRNG_IDS_DIR="$WORK_ROOT/results"
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
python3 "$REPO/experiments/liberoplus/pairedrng/make_pairedrng_worklist.py" \
  --ids-dir "$PAIREDRNG_IDS_DIR" --out "$WORK_ROOT/pairedrng_worklist.jsonl"
python3 - <<'PYCODE'
import json, os, subprocess
from pathlib import Path
for line in (Path(os.environ['WORK_ROOT']) / 'pairedrng_worklist.jsonl').read_text().splitlines():
    subprocess.run(json.loads(line)['command'], shell=True, executable='/bin/bash', check=True)
PYCODE
"$WORK_ROOT/venvLP/bin/python" "$REPO/experiments/liberoplus/pairedrng/pairedrng_analyze.py" --all-models \
  --results "$WORK_ROOT/results" --ids-dir "$PAIREDRNG_IDS_DIR" \
  --out "$WORK_ROOT/analysis_pairedrng/pairedrng_all_models.txt"
```

For the CPU commands below, first complete the [analysis setup](../README.md#analysis-setup). GPU commands run in `WORK_ROOT`.

## Seeded replication protocol details


The ten labels are `pi0 pi05 smolvla smolvla_plus vlajepa molmoact2 xvla evo1 oft
oftplus_sii`. All use shipped configurations, including matrix camera maps and
X-VLA absolute control. Conditions are `shipped` (as delivered) and `repaired`.
The latter preserves rewritten-language instructions exactly as the existing route does.
Seeds are 101, 202 and 303. The existing fixed 100-instance roster per suite is reused,
with one episode/instance and four slices of 25. START is a zero-based position in
that roster, not a benchmark instance ID. No contiguous range is substituted for it.

```bash
cd "$WORK_ROOT"
# Only when the existing rosters do not yet exist:
"$WORK_ROOT/venvLP/bin/python" "$REPO/experiments/liberoplus/fold/label_suite.py" \
  --out-dir "$WORK_ROOT/results"
python3 "$REPO/experiments/liberoplus/pairedrng/pairedrng_setup.py" \
  --labels-dir "$WORK_ROOT/results"
export PAIREDRNG_IDS_DIR="$WORK_ROOT/results"

# One cell: DRY_RUN prints the resolved route/environment without loading models.
MODEL=xvla SUITE=libero_object CONDITION=repaired SEED=101 START=0 COUNT=25 \
  DRY_RUN=1 bash "$REPO/experiments/liberoplus/pairedrng/run_pairedrng.sh"
MODEL=xvla SUITE=libero_object CONDITION=repaired SEED=101 START=0 COUNT=25 \
  CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 \
  bash "$REPO/experiments/liberoplus/pairedrng/run_pairedrng.sh"

python3 "$REPO/experiments/liberoplus/pairedrng/make_pairedrng_worklist.py" \
  --ids-dir "$PAIREDRNG_IDS_DIR" --out "$WORK_ROOT/pairedrng_worklist.jsonl"
# A cluster wrapper runs each row's `command` with REPO and WORK_ROOT exported,
# assigning CUDA_VISIBLE_DEVICES and MUJOCO_EGL_DEVICE_ID to its GPU slot.
# Sequential execution on one GPU is also possible:
python3 - <<'PY'
import json, os, subprocess
from pathlib import Path
for line in (Path(os.environ['WORK_ROOT']) / 'pairedrng_worklist.jsonl').read_text().splitlines():
    subprocess.run(json.loads(line)['command'], shell=True, executable='/bin/bash', check=True)
PY

python3 "$REPO/experiments/liberoplus/pairedrng/pairedrng_analyze.py" --all-models \
  --results "$WORK_ROOT/results" --ids-dir "$PAIREDRNG_IDS_DIR" \
  --out "$WORK_ROOT/analysis_pairedrng/pairedrng_all_models.txt"
```

The worklist contains **960 jobs**, **2,400 episodes/model** (600/suite),
**24,000 total**. The launcher selects `WORK_ROOT/venvLP/bin` or `venvOFT/bin`
without requiring an activated environment. It clears horizon/extra-argument overrides,
uses the matrix roster for LeRobot, and resolves OFT checkpoints using the existing route.
New output paths for both routes are
`results/eval/pairedrng/<suite>/<model>_seed<seed>/<condition>/chunk_sel100_<start>_<end>/eval_info.json`.
A final JSON skips the cell. OFT additionally retains its native EVAL logs in that directory.

LeRobot uses the existing `_instance_seed.py`: after reset it seeds Python random,
NumPy, torch CPU and all CUDA RNGs with
`(replicate_seed * 1000003 + instance_id * 7919 + episode) % (2**31 - 1)`.
The OFT evaluator previously had only a process seed. Its opt-in `pairedrng_hook.py`
uses the same formula after each environment reset and seeds precisely those same RNGs.
It does **not** reseed the simulator reset or change the initial-state selection;
the sole trial uses the instance's first benchmark initial state. The hook uses actual
instance IDs rather than the proxy suite's local indices. It validates the pinned upstream
`run_task`/`run_episode` API, rejects skipped/missing trials, records instruction and seeds,
and publishes JSON only after the full evaluator returns with the exact requested roster.
Upstream rollout exceptions normally become failed outcomes; the new replication hook
raises them instead. Matrix evaluations do not install the hook.

The new analysis requires all ten models and reports each seed, pooled seeds, each
suite and an equal-weight pooled-suite result. It reports success under both conditions,
repair effects, and the sample standard deviation of the three seed effects. Separate
95% bootstrap intervals resample (a) paired instances with all seeds together, stratified
by suite, and (b) the three paired seeds with the roster fixed. Both use 10,000 draws,
seed 20260924. Seed intervals with only three seeds have limited resolution. JSON and
plain text are written side by side. Invalid outcomes, duplicate IDs, incomplete rosters,
and missing cells fail explicitly.

Compatibility: the analysis reads existing `<model>_r1|r2|r3/.../chunk_sel100/eval_info.json`
when the corresponding new sliced cell is absent. If any new slices exist, they must
cover all 100 IDs; legacy and sliced records are never mixed. Legacy files lack seed
provenance, so r1/r2/r3 are interpreted as 101/202/303 as in the original protocol.
The old analyzer without `--all-models` is unchanged, including its report filename.
It requires pi0, pi05, SmolVLA and SmolVLA+ at default and h=10. The new report follows
the requested shipped-horizon population and does not require h=10 results.

## CPU tests

```bash
python -m pytest "$REPO/tests/standard_libero/test_instruction_replication.py" -q
python -m pytest "$REPO/tests/standard_libero/pinned_reruns" -q
python -m pytest "$REPO/tests/liberoplus" -q
```

These test scheduling, vocabulary, deterministic assignment, recording, strict analysis,
legacy reading and a simulated OFT hook. They do not substitute for GPU rollout checks.
The existing pinned tests that require `LIBERO_VANILLA_ROOT` skip when it is unset.
