#!/usr/bin/env bash
# Fine-tunes pi0.5 or SmolVLA on one LIBERO-Object task's own human demonstrations, the episodes of
# that task in HuggingFaceVLA/libero (human_episodes.py), with the recipe of run_finetune.sh:
# lr 2.5e-5, 1,000 warm-up steps, cosine decay over 12,000 steps, batch 16, training seed TSEED.
# pi0.5 trains in bfloat16 from pi05_libero_ckpt; SmolVLA trains from smolvla_official_ckpt in the
# checkpoint's own dtype with the camera-key map its evaluation uses. The normalization statistics
# are the dataset's, as lerobot-train sets them for any dataset.
#
#   MODEL=pi05|smolvla TASK=<0-9> TSEED=<seed> HUMAN_DATA_ROOT=<HuggingFaceVLA/libero snapshot> \
#     bash run_finetune_human.sh
#
# Run from the working directory that holds the base checkpoints. Only the final checkpoint is
# saved; a run whose final checkpoint exists is skipped. RUN_TAG (default empty) is appended to the
# output directory, for a short timing run (e.g. STEPS=300 RUN_TAG=_smoke300).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:?}"; TASK="${TASK:?}"; TSEED="${TSEED:?}"; ROOT="${HUMAN_DATA_ROOT:?}"
STEPS="${STEPS:-12000}"

export TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_DISABLE=1 MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_DATASETS_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1 ROBOSUITE_LOG_FILE=/dev/null

case "$MODEL" in
  pi05)    BASE=pi05_libero_ckpt;      MODEL_ARGS=(--policy.dtype=bfloat16) ;;
  smolvla) BASE=smolvla_official_ckpt; MODEL_ARGS=('--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}') ;;
  *) echo "FT_ABORT unknown MODEL $MODEL"; exit 2 ;;
esac

EPS="$(python3 "$HERE/human_episodes.py" --root "$ROOT" --task "$TASK")"
OUT="outputs/train/${MODEL}_vla_human_task${TASK}_ts${TSEED}${RUN_TAG:-}"
if [[ -f "$OUT/checkpoints/last/pretrained_model/train_config.json" ]]; then
  echo "FT_SKIP final checkpoint exists $OUT"
  exit 0
fi
rm -rf "$OUT"; mkdir -p outputs/logs
echo "FT_START model=$MODEL task=$TASK tseed=$TSEED steps=$STEPS episodes=$EPS"

set +e
stdbuf -oL lerobot-train \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --dataset.root="$ROOT" \
  --dataset.episodes="[$EPS]" \
  --policy.path="$BASE" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=2.5e-5 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps="$STEPS" \
  --output_dir="$OUT" \
  --batch_size=16 \
  --steps="$STEPS" \
  --seed="$TSEED" \
  --save_freq="$STEPS" \
  --log_freq=100 \
  --num_workers=4 \
  --wandb.enable=false \
  --env_eval_freq=0 "${MODEL_ARGS[@]}" > "outputs/logs/ft_human_${MODEL}_t${TASK}_ts${TSEED}.log" 2>&1
STATUS=$?
set -e
echo "FT_EXIT=$STATUS"
if [[ "$STATUS" -eq 0 ]]; then
  [[ -f "$OUT/checkpoints/last/pretrained_model/train_config.json" ]] || { echo "FT_ABORT no final checkpoint in $OUT"; exit 4; }
  # The optimizer state is not needed for evaluation and is most of the checkpoint's size.
  rm -rf "$OUT/checkpoints/last/training_state"
fi
exit "$STATUS"
