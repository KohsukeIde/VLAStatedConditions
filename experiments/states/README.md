# Initial-state study

Section 4.1 and Appendix B.

Commands run from the repository root unless they `cd` first; `REPO` is this checkout and `WORK_ROOT` the working directory (see [setup](../../setup/README.md)).

The target object of each LIBERO-Object task is moved to five positions 4 to 12 cm from where the standard initial states place it, and each position is evaluated from initial states 0 to 19 under seeds 0, 1 and 2. `experiments/states/worklist/pc_worklist.jsonl.gz` lists every evaluation of the state and adaptation studies (7,251 items): checkpoint, task, translation (`dx`, `dy`), start seed, 20 episodes, executed horizon (`nact`, `null` for the checkpoint's own), dtype, camera-key map, control mode, the `RS_*` environment the object-translation hook reads, and the exact evaluator arguments. `campaign_policies.json` beside it lists the checkpoints of each campaign in the order the analyses expect them. The runner pins episode *e* to initial state *e*, checks the state it passes to the simulator, and writes one record per episode; an evaluation whose validated record already exists is skipped, so a run can be resumed.

**Environment.** LeRobot 0.5.2 (see [setup](../../setup/README.md)), with the object-translation hook applied to `lerobot/envs/libero.py` by `setup/lerobot_state/patch_libero.py`. `WORK_ROOT` holds the checkpoints under the names the worklist uses (`pi0_official_ckpt`, `pi05_libero_ckpt`, `smolvla_official_ckpt`, `smolvlap_official_ckpt`, `vlajepa_official_ckpt`, `ckpts/xvla`), which `setup/checkpoints/fetch_checkpoints.sh` creates; the script also caches the Hub repositories the policies load at start (`Shangy/extracted_paligemma_pi05`, `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`) and the `HuggingFaceVLA/libero` dataset metadata. Nothing is forced offline; set `HF_HUB_OFFLINE=1` yourself once the cache is filled.

**Run.** Every GPU runs one evaluation at a time; `GPUS_PER_NODE` defaults to the number of visible NVIDIA devices, `GPU_IDS` selects device indices, slot *i* uses the *i*-th of them (`CUDA_VISIBLE_DEVICES` and `MUJOCO_EGL_DEVICE_ID`).

```bash
cd "$WORK_ROOT"
gzip -dc "$REPO/experiments/states/worklist/pc_worklist.jsonl.gz" > worklist.jsonl
PIN_CERT_ROOT="$WORK_ROOT" DRY_RUN=1 bash "$REPO/experiments/states/scratch/run_pin_cert.sh" worklist.jsonl   # prints every cell and its command
PIN_CERT_ROOT="$WORK_ROOT" bash "$REPO/experiments/states/scratch/run_pin_cert.sh" worklist.jsonl
python "$REPO/experiments/states/scratch/pin_cert_validate.py" --root . --worklist worklist.jsonl
```

The worklist is grouped: `C2` is the state study at each model's default horizon (`part` `state_default`, 1,080 evaluations), `C3` and the `state_h10` part of `BREADTH` are the same study at ten executed actions, the `state_h5_pi05` part is pi0.5 at five actions, `C4` holds the adaptation runs with all 200 demonstrations (`adaptation_core`), the normalization controls (`normalization`, `legacy_normalization`) and the zero-update controls (`zero_update`), and the `adaptation_*` parts of `BREADTH` hold the other six regimes. A subset can be run by filtering `worklist.jsonl` on `group` or `part`; the analyses below skip what is not complete. The adaptation items need the fine-tuned checkpoints of the [adaptation study](../adaptation/README.md) under `outputs/train/` and `zu_ckpts/`.

**Analyze.** One driver exports the validated records and runs every analysis step in order:

```bash
python "$REPO/experiments/states/analyze.py" --root "$WORK_ROOT" --worklist worklist.jsonl --out "$WORK_ROOT/analysis"
```

It writes `analysis/export/` (per-campaign row files, per-evaluation `eval_info.json` copies, campaign manifests, the episode harvest CSV and `pinned_episodes.jsonl.gz` with every episode), checks that each analysis script reads every evaluation exactly once (`export/parser_gate.json`), then runs, with explicit arguments and logs in `analysis/logs/`:

| Step | Script (`experiments/states/analysis/` unless noted) | Output under `analysis/` | Paper |
|---|---|---|---|
| reference-selected conditions | `build_reference_masks.py` (VLA-JEPA three-seed mean success at least 0.75, tasks 0, 5, 8) | `reference_masks/REFERENCE_MASKS.v1.json` | Section 4.1 |
| certification table | `make_multitask_certification_table.py` | `state/multitask_certification.json` | Section 4.1, Appendix B |
| mask cross-check | the driver: the certification table's mask, the mask artifact and a direct count of the reference episodes must agree | `reference_masks/pinned_mask_crosscheck.json` (27 of 50 conditions) | Section 4.1 |
| X-VLA merge | `merge_xvla_support.py` | `certification_with_xvla.json` | Section 4.1 |
| thresholds 50/75/90% | `make_multitask_sensitivity.py` | `state/tau_sensitivity.json` | Appendix B |
| suite-level inversion | `make_suite_level_inversion.py` (20,000 replicates) | `state/suite_level_inversion.json` | Appendix B |
| ordering families | `make_inversion_familywise.py` and `make_state_cluster_inversion*.py` | `state/inversion_multiplicity*.json`, `state/field_contrast_intervals*.json` | Section 4.1, Appendix B |
| h=10 panel | `build_horizon_support.py` (mask held at the default horizon) | `horizon_support.json`, `tables/horizon_*.tex` | Sections 4.1 and 4.3 |
| gap change intervals | `build_gap_change_intervals.py` (2,000 paired draws over initial states) | `gap_change_intervals.json`, `tables/gap_change_numbers.tex` | Section 4.3 |
| pi0.5 at h=5 | `build_h5_pi05.py` | `horizon_support_h5_pi05.json` | Section 4.3 |
| adaptation contrasts | `experiments/adaptation/analysis/aggregate_o1.py` | `adaptation/o1.json` | Section 4.1, Appendix B |
| fixed-statistics control | `experiments/adaptation/normalization/analyze_basestats_ft.py` at h=5 and h=10 | `normalization/basestats_ft_h{5,10}.json` | Section 4.1, Appendix B |
| zero-update control | `experiments/adaptation/normalization/analyze_zero_update.py` | `normalization/zero_update_h5.json` | Appendix B |

Certification covers all ten tasks and reports standard score, reference-selected success and gap. Ordering families use 100,000 replicates, resampling initial states within tasks. Adaptation uses 21 contrasts with a joint bootstrap of 20,000 replicates and simultaneous one-sided bounds.

`analysis/analysis_manifest.json` records every command, exit code and output hash. `--replicates N` runs the bootstraps with fewer draws for a quick look (the outputs are then not the paper's values); `--skip-export` reuses an existing `--workspace`; `--dry-run` prints the plan.

`run_scripted_reference.sh` runs the scripted controller with access to the simulator state on task 0, and `run_official_state_variation.sh` measures how far the standard initial states move each object (Appendix B); both write into the current directory.

**Expected outputs** (`analyze.py` on the recorded episodes): 27 of 50 translated conditions reference-selected (5, 3, 4, 2, 2, 2, 2, 1, 4, 2 per task); state-study rows (for example pi0.5: standard 0.857, reference-selected 0.402 at the default horizon, 0.982 and 0.895 at h=10, gap change -0.368 with 95% interval [-0.413, -0.324]); 21 of 21 adaptation contrasts damaged with worst simultaneous upper bound -13.5 points, 7 of 21 (15 of 21) contrasts keep the standard score within 5 (10) points of the base model; fixed-statistics losses of 46.8 to 92.2 points at h=5 and zero-update losses of 17.3 to 47.5 points on three tasks.

For the CPU commands below, first complete the [analysis setup](../README.md#analysis-setup). GPU commands run in `WORK_ROOT`.

## Reference selection as a comparison criterion

The reference-margin analysis changes the reference and threshold while holding the compared episodes fixed, at default horizons and h=10. The held-out comparison evaluates five further translations per task and computes simultaneous intervals over the ten pairs (Appendix B.3).

**CPU: rebuild from released records.** After the [common setup](../README.md#analysis-setup), run:
```bash
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_reference_margins.py"
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_states_extra.py"
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_app_states_extra.py"
```

**GPU: rerun evaluations.** Activate LeRobot 0.5.2. This extracts the original state-study cells, then generates the follow-up worklists. Fresh reference rollouts are included because the state builder reads them alongside the held-out results.

```bash
cd "$WORK_ROOT"
python3 "$REPO/experiments/states/worklist/make_extra_worklists.py" \
  --template "$REPO/experiments/states/worklist/pc_worklist.jsonl.gz" \
  --out "$WORK_ROOT/extra_worklists"
python3 - <<'PYCODE'
import gzip, json, os
from pathlib import Path
root = Path(os.environ['WORK_ROOT'])
source = Path(os.environ['REPO']) / 'experiments/states/worklist/pc_worklist.jsonl.gz'
with gzip.open(source, 'rt') as src, (root / 'extra_worklists/state.jsonl').open('w') as dst:
    for line in src:
        if json.loads(line)['part'].startswith('state_'):
            dst.write(line)
PYCODE
for campaign in state refseed heldout_ref heldout_h10; do
  PIN_CERT_ROOT="$WORK_ROOT" GPU_IDS=0 bash "$REPO/experiments/states/scratch/run_pin_cert.sh" \
    "$WORK_ROOT/extra_worklists/$campaign.jsonl"
done
```


## Independence of reference rollouts and selection uncertainty

The bootstrap repeats reference selection in each of 10,000 paired initial-state draws. Fresh VLA-JEPA rollouts use seeds 100, 200 and 300 on the original initial states (Appendix B.3). The [preceding commands](#reference-selection-as-a-comparison-criterion) rebuild both analyses on CPU and rerun the original, fresh-reference and held-out evaluations on GPU. Appendix A.2 explains the conditional intervals in the main tables.
