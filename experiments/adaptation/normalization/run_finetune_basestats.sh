#!/usr/bin/env bash
# Base-statistics normalization control: the same fine-tuning recipe as
# experiments/adaptation/train/run_finetune.sh, with the dataset-side
# action/state normalization statistics fixed to the base checkpoint's
# statistics, plus an explicit pre-training dataset check and post-training
# checkpoint checks (normalizer equality, rotation-output equality).
#
# Prerequisites, in the working directory:
#   pi05_libero_ckpt                                   the base checkpoint (fetch_checkpoints.sh)
#   lerobot_data/libero_vla_genesis/<ARM>_n200_task<TASK>
#                                                      the recorded demonstrations (run_record_demos.sh)
#   outputs/train/pi05_vla_<ARM>_n200_task<TASK>_ts<TSEED>/checkpoints/last/pretrained_model/train_config.json
#                                                      the plain fine-tuning run of the same task and
#                                                      seed (run_finetune.sh); its configuration is the
#                                                      reference the normalizer check compares with
# The fixed-statistics dataset <...>_basestats is created here from the recorded one when it does
# not exist yet (make_basestats_dataset.py: the same frames, the base checkpoint's statistics).
#
# The paper's full sweep is ARM=curated, TASK in {0, 5, 8}, TSEED in {1, 2, 3}
# (nine runs); loop over TASK/TSEED and invoke this script once per pair. A run
# whose final checkpoint already exists is skipped.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARM="${ARM:?}"; TASK="${TASK:?}"; TSEED="${TSEED:?}"

export TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_DISABLE=1 MUJOCO_GL=egl
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1 ROBOSUITE_LOG_FILE=/dev/null
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

DATASET_NAMESPACE="${DATASET_NAMESPACE:-local}"
DATA_ROOT="lerobot_data/libero_vla_genesis/${ARM}_n200_task${TASK}_basestats"
SRC_ROOT="lerobot_data/libero_vla_genesis/${ARM}_n200_task${TASK}"
BASE_NORMALIZER="pi05_libero_ckpt/policy_preprocessor_step_2_normalizer_processor.safetensors"
CONTROL="${CONTROL:-full}"
NEPS="${NEPS:-200}"
SUBSET="${SUBSET:-first}"
EXPOSURE="${EXPOSURE:-updates}"
STEPS="${STEPS:-12000}"
DECAY_STEPS="${DECAY_STEPS:-12000}"
EXTRA="${OUT_EXTRA:-}"
SUFFIX="_bs"; CTRL_ARGS=()

if [[ "$NEPS" != "200" ]]; then
  if [[ "$SUBSET" == "first" ]]; then
    EPS="$(seq -s, 0 $((NEPS-1)))"
    SUFFIX="${SUFFIX}_n${NEPS}"
  else
    EPS="$(python3 -c "import random;r=random.Random($SUBSET);print(','.join(map(str,sorted(r.sample(range(200),$NEPS)))))")"
    SUFFIX="${SUFFIX}_n${NEPS}s${SUBSET}"
  fi
  CTRL_ARGS+=("--dataset.episodes=[$EPS]")
fi
if [[ "$EXPOSURE" == "epoch" ]]; then
  STEPS=$(( 12000 * NEPS / 200 ))
  SUFFIX="${SUFFIX}_ep"
fi
if [[ "$CONTROL" == "frozen" ]]; then
  SUFFIX="${SUFFIX}_frz"
  CTRL_ARGS+=(--policy.train_expert_only=true --policy.freeze_vision_encoder=true)
fi
SUFFIX="${SUFFIX}${EXTRA}"

OUT="outputs/train/pi05_vla_${ARM}_n200_task${TASK}_ts${TSEED}${SUFFIX}"
REF_CONFIG="outputs/train/pi05_vla_${ARM}_n200_task${TASK}_ts${TSEED}/checkpoints/last/pretrained_model/train_config.json"
FINAL_STEP="$(printf '%06d' "$STEPS")"
if [[ -f "$OUT/checkpoints/last/pretrained_model/train_config.json" && "$(readlink "$OUT/checkpoints/last")" == "$FINAL_STEP" ]]; then
  echo "FT_SKIP final checkpoint exists $OUT"
  exit 0
fi
if [[ -e "$OUT" || -L "$OUT" ]]; then
  echo "FT_ABORT output-exists-incomplete $OUT (remove it to rerun)"
  exit 5
fi
mkdir -p outputs/logs
[[ -d "$SRC_ROOT" ]] || { echo "FT_ABORT missing recorded dataset $SRC_ROOT (run_record_demos.sh)"; exit 3; }
[[ -f "$BASE_NORMALIZER" ]] || { echo "FT_ABORT missing base normalizer $BASE_NORMALIZER"; exit 3; }
[[ -f "$REF_CONFIG" ]] || { echo "FT_ABORT missing plain run configuration $REF_CONFIG (run_finetune.sh with the same ARM/TASK/TSEED first)"; exit 3; }
if [[ ! -d "$DATA_ROOT" ]]; then
  echo "FT_PREP creating fixed-statistics dataset $DATA_ROOT"
  python3 "$HERE/make_basestats_dataset.py" --src "$SRC_ROOT" --dst "$DATA_ROOT" --base-normalizer "$BASE_NORMALIZER"
fi
echo "FT_START arm=$ARM task=$TASK tseed=$TSEED steps=$STEPS decay_steps=$DECAY_STEPS control=$CONTROL neps=$NEPS subset=$SUBSET exposure=$EXPOSURE"

python3 "$HERE/check_normalizer_equals_base.py" --dataset "$DATA_ROOT" --src-dataset "$SRC_ROOT" \
  --base-normalizer "$BASE_NORMALIZER"

stdbuf -oL lerobot-train \
  --dataset.repo_id="${DATASET_NAMESPACE}/libero-${ARM}-n200-task${TASK}-basestats" \
  --dataset.root="$DATA_ROOT" \
  --policy.path=pi05_libero_ckpt \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=2.5e-5 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps="$DECAY_STEPS" \
  --output_dir="$OUT" \
  --batch_size=16 \
  --steps="$STEPS" \
  --seed="$TSEED" "${CTRL_ARGS[@]}" \
  --save_freq=3000 \
  --log_freq=100 \
  --num_workers=4 \
  --wandb.enable=false \
  --env_eval_freq=0

if [[ "$(readlink "$OUT/checkpoints/last")" != "$FINAL_STEP" ]]; then
  echo "FT_ABORT last-not-final"
  exit 6
fi

CHECK_ARGS=()
if [[ -n "$EXTRA" ]]; then CHECK_ARGS+=(--smoke); fi
python3 "$HERE/check_normalizer_equals_base.py" \
  --checkpoint "$OUT/checkpoints/last/pretrained_model" --base-ckpt pi05_libero_ckpt \
  --reference-train-config "$REF_CONFIG" \
  "${CHECK_ARGS[@]}" --out "$OUT/NORMALIZER_CHECK.json"
norm_rc=$?
echo "FT_NORMCHECK=$([[ $norm_rc -eq 0 ]] && echo PASS || echo FAIL)"

python3 "$HERE/check_rotation_output.py" \
  --checkpoint "$OUT/checkpoints/last/pretrained_model" --base-ckpt pi05_libero_ckpt \
  --expect base --dataset "$DATA_ROOT" --out "$OUT/ROTATION_CHECK.json"
rot_rc=$?
echo "FT_ROTCHECK=$([[ $rot_rc -eq 0 ]] && echo PASS || echo FAIL)"

[[ $norm_rc -eq 0 ]] || exit "$norm_rc"
[[ $rot_rc -eq 0 ]] || exit "$rot_rc"
echo FT_DONE
