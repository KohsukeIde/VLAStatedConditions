#!/usr/bin/env bash
# Fine-tunes MODEL=pi05 (default) or MODEL=smolvla on one LIBERO-Object task's demonstration set with an
# explicit training seed. Same recipe throughout (lr 2.5e-5, 12000-step
# default budget, batch 16; pi05 uses bf16); ARM / TASK / TSEED select the run, and
# CONTROL / NEPS / SUBSET / EXPOSURE select the regime:
#
#   full             (defaults: NEPS=200)
#   first-50         NEPS=50 SUBSET=first
#   random-50 (x3)   NEPS=50 SUBSET=11|12|13   (any RNG seed distinct from "first")
#   epoch-matched    NEPS=50 SUBSET=<seed> EXPOSURE=epoch   (or SUBSET=first)
#   frozen           CONTROL=frozen            (train_expert_only + freeze_vision_encoder)
#
# NEPS<200 trains on a subset of the recorded demonstrations at the SAME
# 12000-step budget (SUBSET=first: contiguous first NEPS; SUBSET=<seed>: a
# random NEPS drawn with that RNG seed) unless EXPOSURE=epoch, which instead
# scales the step budget to 12000*NEPS/200 so every regime sees each
# demonstration the same number of times.
#
# Run from the working directory that holds pi05_libero_ckpt and the recorded
# dataset lerobot_data/libero_vla_genesis/<ARM>_n200_task<TASK> (run_record_demos.sh).
# A run whose final checkpoint already exists is skipped. The final checkpoint's
# train_config.json is the reference that the base-statistics control
# (../normalization/run_finetune_basestats.sh) compares its own configuration with.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARM="${ARM:?}"; TASK="${TASK:?}"; TSEED="${TSEED:?}"

export TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_DISABLE=1 MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1 ROBOSUITE_LOG_FILE=/dev/null

MODEL="${MODEL:-pi05}"
POLICY_ARGS=()
LOG_PREFIX=""
case "$MODEL" in
  pi05) POLICY_ARGS=(--policy.path=pi05_libero_ckpt --policy.dtype=bfloat16) ;;
  smolvla)
    POLICY_ARGS=(--policy.path=smolvla_official_ckpt
      '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
      --policy.train_expert_only=false --policy.freeze_vision_encoder=false --policy.train_state_proj=true)
    LOG_PREFIX="smolvla_"
    ;;
  *) echo "FT_ABORT MODEL must be pi05 or smolvla" >&2; exit 2 ;;
esac
DATASET_NAMESPACE="${DATASET_NAMESPACE:-local}"
DATA_ROOT="lerobot_data/libero_vla_genesis/${ARM}_n200_task${TASK}"
CONTROL="${CONTROL:-full}"
NEPS="${NEPS:-200}"
SUBSET="${SUBSET:-first}"
EXPOSURE="${EXPOSURE:-updates}"

SUFFIX=""; CTRL_ARGS=""
if [[ "$NEPS" != "200" ]]; then
  if [[ "$SUBSET" == "first" ]]; then
    EPS="$(seq -s, 0 $((NEPS-1)))"
    SUFFIX="_n${NEPS}"
  else
    EPS="$(python3 -c "import random;r=random.Random($SUBSET);print(','.join(map(str,sorted(r.sample(range(200),$NEPS)))))")"
    SUFFIX="_n${NEPS}s${SUBSET}"
  fi
  CTRL_ARGS="--dataset.episodes=[$EPS]"
fi
if [[ "$EXPOSURE" == "epoch" ]]; then
  # matched passes-per-demo: 12000 * (NEPS/200)
  STEPS_OVERRIDE=$(( 12000 * NEPS / 200 ))
  SUFFIX="${SUFFIX}_ep"
fi
if [[ "$CONTROL" == "frozen" ]]; then
  SUFFIX="${SUFFIX}_frz"
  CTRL_ARGS="$CTRL_ARGS --policy.train_expert_only=true --policy.freeze_vision_encoder=true"
fi

OUT="outputs/train/${MODEL}_vla_${ARM}_n200_task${TASK}_ts${TSEED}${SUFFIX}"
STEPS="${STEPS_OVERRIDE:-${STEPS:-12000}}"
[[ -d "$DATA_ROOT" ]] || { echo "FT_ABORT missing dataset $DATA_ROOT"; exit 3; }
if [[ -f "$OUT/checkpoints/last/pretrained_model/train_config.json" ]]; then
  echo "FT_SKIP final checkpoint exists $OUT"
  exit 0
fi
rm -rf "$OUT"; mkdir -p outputs/logs
echo FT_START model=$MODEL arm=$ARM task=$TASK tseed=$TSEED steps=$STEPS control=$CONTROL neps=$NEPS subset=$SUBSET exposure=$EXPOSURE

stdbuf -oL lerobot-train \
  --dataset.repo_id="${DATASET_NAMESPACE}/libero-${ARM}-n200-task${TASK}" \
  --dataset.root="$DATA_ROOT" \
  "${POLICY_ARGS[@]}" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=2.5e-5 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps="$STEPS" \
  --output_dir="$OUT" \
  --batch_size=16 \
  --steps="$STEPS" \
  --seed="$TSEED" $CTRL_ARGS \
  --save_freq=3000 \
  --log_freq=100 \
  --num_workers=4 \
  --wandb.enable=false \
  --env_eval_freq=0 > "outputs/logs/ft_${LOG_PREFIX}${ARM}_t${TASK}_ts${TSEED}${SUFFIX}.log" 2>&1
echo "FT_EXIT=$?"
