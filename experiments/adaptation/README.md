# Adaptation case study

Section 4.1 and Appendix B.

Commands run from the repository root unless they `cd` first; `REPO` is this checkout and `WORK_ROOT` the working directory (see [setup](../../setup/README.md)).

A scripted controller records 200 demonstrations for each of tasks 0, 5 and 8, and pi0.5 is fine-tuned on them in seven regimes with training seeds 1, 2 and 3. All commands run in `WORK_ROOT`, which holds `pi05_libero_ckpt`.

```bash
for task in 0 5 8; do TASK=$task bash "$REPO/experiments/adaptation/train/run_record_demos.sh"; done
for task in 0 5 8; do for seed in 1 2 3; do
  ARM=curated TASK=$task TSEED=$seed bash "$REPO/experiments/adaptation/train/run_finetune.sh"                      # all 200 demonstrations
  ARM=curated TASK=$task TSEED=$seed CONTROL=frozen bash "$REPO/experiments/adaptation/train/run_finetune.sh"       # action expert only
  ARM=curated TASK=$task TSEED=$seed NEPS=50 SUBSET=first bash "$REPO/experiments/adaptation/train/run_finetune.sh" # first 50
  for subset in 11 12 13; do
    ARM=curated TASK=$task TSEED=$seed NEPS=50 SUBSET=$subset bash "$REPO/experiments/adaptation/train/run_finetune.sh"
    ARM=curated TASK=$task TSEED=$seed NEPS=50 SUBSET=$subset CONTROL=frozen bash "$REPO/experiments/adaptation/train/run_finetune.sh"
    ARM=curated TASK=$task TSEED=$seed NEPS=50 SUBSET=$subset EXPOSURE=epoch bash "$REPO/experiments/adaptation/train/run_finetune.sh"
    ARM=curated TASK=$task TSEED=$seed NEPS=50 SUBSET=$subset EXPOSURE=epoch CONTROL=frozen bash "$REPO/experiments/adaptation/train/run_finetune.sh"
  done
done; done
```

Set `MODEL=smolvla` to train from `smolvla_official_ckpt` with its own dtype, the image-to-camera rename map, and the whole model trainable. `MODEL=pi05` is the default. Both use the same learning rate, warm-up, decay, batch, step budget and seed handling. SmolVLA outputs use `outputs/train/smolvla_vla_<ARM>_n200_task<T>_ts<S><suffix>`. Set `DATASET_NAMESPACE` to the namespace recorded in your training configuration when comparing dataset identifiers.

`run_record_demos.sh` writes `lerobot_data/libero_vla_genesis/curated_n200_task<T>` in the schema of `HuggingFaceVLA/libero` (checked against the cached dataset metadata when present). `run_finetune.sh` documents the regime variables at its top: `NEPS=50 SUBSET=first` (first 50), `NEPS=50 SUBSET=11|12|13` (three random subsets of 50), `EXPOSURE=epoch` (updates scaled with the number of demonstrations) and `CONTROL=frozen` (action expert only). Fine-tuning uses learning rate 2.5e-5, 1,000 warm-up steps, batch size 16 and 12,000 steps (pi05 uses bfloat16); a run whose final checkpoint exists is skipped. The checkpoints land under `outputs/train/pi05_vla_curated_n200_task<T>_ts<S><suffix>/checkpoints/last/pretrained_model`, the paths the worklist names, and are evaluated through the worklist of the [initial-state study](../states/README.md) with five executed actions (parts `adaptation_core` and `adaptation_*`). `aggregate_o1.py` computes the 21 task-regime contrasts with a joint hierarchical bootstrap and simultaneous one-sided bounds (run by `analyze.py`).

The normalization controls need the plain runs of all three seeds first:

```bash
for task in 0 5 8; do for seed in 1 2 3; do
  ARM=curated TASK=$task TSEED=$seed bash "$REPO/experiments/adaptation/normalization/run_finetune_basestats.sh"
done; done
bash "$REPO/experiments/adaptation/normalization/run_zero_update_checkpoints.sh"
```

`run_finetune_basestats.sh` creates the fixed-statistics copy of the dataset (`make_basestats_dataset.py`: the same frames with the base checkpoint's action and state statistics), checks it, trains with the same recipe, and checks the resulting checkpoint's normalizer and rotation output against the plain run's `train_config.json`; its checkpoints (`..._bs`) are evaluated through the worklist parts `normalization` and `legacy_normalization` at h=5 and h=10 and analysed by `analyze_basestats_ft.py`. `run_zero_update_checkpoints.sh` builds `zu_ckpts/t<T>_Z10`, `t<T>_Z01`, `t<T>_Z11` and `Z00rot0` (base weights with the adapted input statistics, output statistics, both, or neither) and inspects the normalization pipeline; they are evaluated through the worklist part `zero_update` and analysed by `analyze_zero_update.py`.

For the CPU commands below, first complete the [analysis setup](../README.md#analysis-setup). GPU commands run in `WORK_ROOT`.

## Human-demonstration adaptation

Both pi0.5 and SmolVLA were fine-tuned on each of the ten LIBERO-Object tasks' human demonstrations with three training seeds, then evaluated at h=5 and h=10 (Appendix B.4). Randomized appended text has its commands in [random appended words](../standard_libero/README.md#random-appended-words).

**CPU: rebuild from released records.** After the [common setup](../README.md#analysis-setup), run:
```bash
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_adaptation_extra.py"
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_app_states_extra.py"
```

**GPU: train and evaluate.** Activate LeRobot 0.5.2, complete the [original state evaluations](../states/README.md#reference-selection-as-a-comparison-criterion), and set `HUMAN_DATA_ROOT` to a local snapshot of the `HuggingFaceVLA/libero` dataset. The extra baseline worklist supplies the original pi0.5 h=5 cells used by the adaptation builder.

```bash
cd "$WORK_ROOT"
export HUMAN_DATA_ROOT=/path/to/libero-dataset
for model in pi05 smolvla; do
  for task in 0 1 2 3 4 5 6 7 8 9; do
    for seed in 1 2 3; do
      MODEL=$model TASK=$task TSEED=$seed bash "$REPO/experiments/adaptation/train/run_finetune_human.sh"
    done
  done
done
cd "$WORK_ROOT"
python3 "$REPO/experiments/states/worklist/make_extra_worklists.py" \
  --template "$REPO/experiments/states/worklist/pc_worklist.jsonl.gz" \
  --out "$WORK_ROOT/extra_worklists"
python3 - <<'PYCODE'
import gzip, json, os
from pathlib import Path
root = Path(os.environ['WORK_ROOT'])
source = Path(os.environ['REPO']) / 'experiments/states/worklist/pc_worklist.jsonl.gz'
with gzip.open(source, 'rt') as src, (root / 'extra_worklists/adaptation_base.jsonl').open('w') as dst:
    for line in src:
        item = json.loads(line)
        if item['part'] == 'adaptation_core' and item['policy_path'] == 'pi05_libero_ckpt':
            dst.write(line)
PYCODE
for campaign in adaptation_base base_pi05_h5 base_smolvla_h5 base_h10_std human_pi05 human_smolvla; do
  PIN_CERT_ROOT="$WORK_ROOT" GPU_IDS=0 bash "$REPO/experiments/states/scratch/run_pin_cert.sh" \
    "$WORK_ROOT/extra_worklists/$campaign.jsonl"
done
```

**Scripted controller on every task** (Appendix B.4). The following runs the scripted controller with access to the simulator state on each of the ten tasks.

```bash
cd "$WORK_ROOT"
for task in 0 1 2 3 4 5 6 7 8 9; do
  mkdir -p "task_scan/$task"
  (cd "task_scan/$task"; REF_TASK=$task bash "$REPO/experiments/states/run_scripted_reference.sh")
done
```

For the CPU commands below, first complete the [analysis setup](../README.md#analysis-setup). GPU commands run in `WORK_ROOT`.

## Scripted SmolVLA adaptation

SmolVLA was also fine-tuned on the scripted demonstrations of tasks 0, 5 and 8, with three training seeds and recomputed statistics (Appendix B.4). Shared commands cover [human demonstrations](../adaptation/README.md#human-demonstration-adaptation), [random appended words](../standard_libero/README.md#random-appended-words), and [seeded replication](../liberoplus/README.md#ten-model-seeded-replication).

**CPU: rebuild from released records.** After the [common setup](../README.md#analysis-setup), run:
```bash
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_adaptation_extra.py"
"$CPU_PYTHON" "$REPO/reproduce/scripts/build_app_states_extra.py"
```

**GPU: train and evaluate scripted SmolVLA.** Use LeRobot 0.5.2. Run the state baseline and worklist-generation commands in [reference selection](../states/README.md#reference-selection-as-a-comparison-criterion) first.

```bash
cd "$WORK_ROOT"
for task in 0 5 8; do
  TASK=$task bash "$REPO/experiments/adaptation/train/run_record_demos.sh"
  for seed in 1 2 3; do
    MODEL=smolvla ARM=curated TASK=$task TSEED=$seed \
      bash "$REPO/experiments/adaptation/train/run_finetune.sh"
  done
done
for campaign in base_smolvla_h5 base_h10_std smolvla_scripted; do
  PIN_CERT_ROOT="$WORK_ROOT" GPU_IDS=0 bash "$REPO/experiments/states/scratch/run_pin_cert.sh" \
    "$WORK_ROOT/extra_worklists/$campaign.jsonl"
done
```
