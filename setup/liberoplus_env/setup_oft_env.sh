#!/usr/bin/env bash
# Build the OpenVLA-OFT evaluation environment (openvla-oft with its LIBERO requirements), used by
# experiments/liberoplus/oft and experiments/published_parity/run_oft_vanilla.sh. It is separate
# from venvLP: openvla-oft pins its own transformers fork and Python 3.10.
#
# Usage:
#   bash setup_oft_env.sh <root>        # <root> = the WORK_ROOT that setup_env.sh prepared
#
# Creates <root>/third_party/openvla-oft (pinned) and <root>/venvOFT, and installs the vanilla
# LIBERO checkout that setup_env.sh cloned (third_party/LIBERO-vanilla) into it, as the openvla-oft
# instructions do (`pip install -e LIBERO` plus experiments/robot/libero/libero_requirements.txt).
# Environment variables: PYTHON (interpreter for the venv, default python3.10), TORCH_INDEX_URL
# (extra index for the PyTorch wheels, e.g. https://download.pytorch.org/whl/cu121), FLASH_ATTN=0
# to skip flash-attn (openvla-oft's default attention; the build needs ninja and a CUDA toolkit).
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <root>" >&2
  exit 2
fi
ROOT=$(cd "$1" && pwd)
THIRD_PARTY="$ROOT/third_party"
VENV="$ROOT/venvOFT"
OFT_REPO="$THIRD_PARTY/openvla-oft"
LIBERO_VANILLA_REPO="$THIRD_PARTY/LIBERO-vanilla"
OPENVLA_OFT_SHA=e4287e94541f459edc4feabc4e181f537cd569a8
PY="${PYTHON:-python3.10}"

[[ -d "$LIBERO_VANILLA_REPO/.git" ]] || { echo "ERROR: $LIBERO_VANILLA_REPO missing; run setup_env.sh $ROOT first" >&2; exit 3; }
command -v "$PY" >/dev/null 2>&1 || { echo "ERROR: $PY not found; openvla-oft targets Python 3.10 (set PYTHON=... to override)" >&2; exit 3; }

if [[ -e "$OFT_REPO" ]]; then
  actual=$(git -C "$OFT_REPO" rev-parse HEAD)
  [[ "$actual" == "$OPENVLA_OFT_SHA" ]] || { echo "ERROR: $OFT_REPO is at $actual, expected $OPENVLA_OFT_SHA" >&2; exit 3; }
else
  git clone --no-checkout https://github.com/moojink/openvla-oft.git "$OFT_REPO"
  git -C "$OFT_REPO" checkout --detach "$OPENVLA_OFT_SHA"
fi

[[ -d "$VENV" ]] || "$PY" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  python -m pip install torch torchvision torchaudio --index-url "$TORCH_INDEX_URL"
else
  python -m pip install torch torchvision torchaudio
fi
python -m pip install -e "$OFT_REPO"
if [[ "${FLASH_ATTN:-1}" != 0 ]]; then
  python -m pip install packaging ninja
  python -m pip install "flash-attn==2.5.5" --no-build-isolation
fi
python -m pip install -e "$LIBERO_VANILLA_REPO"
python -m pip install -r "$OFT_REPO/experiments/robot/libero/libero_requirements.txt"

# The LIBERO config setup_env.sh wrote keeps every import non-interactive.
[[ -f "$LIBERO_VANILLA_REPO/.libero_config/config.yaml" ]] || { echo "ERROR: $LIBERO_VANILLA_REPO/.libero_config/config.yaml missing; rerun setup_env.sh" >&2; exit 4; }
(
  cd "$OFT_REPO"
  PYTHONPATH="$LIBERO_VANILLA_REPO:$OFT_REPO${PYTHONPATH:+:$PYTHONPATH}" LIBERO_CONFIG_PATH="$LIBERO_VANILLA_REPO/.libero_config" MUJOCO_GL=egl \
    python -c 'import libero.libero; from libero.libero import benchmark; import experiments.robot.libero.libero_utils; print("openvla-oft import check passed;", benchmark.get_benchmark_dict()["libero_object"]().n_tasks, "LIBERO-Object tasks")' </dev/null
)

cat <<EOF
SETUP_PASS venvOFT=$VENV

Before running experiments/liberoplus/oft or experiments/published_parity/run_oft_vanilla.sh:
  source $VENV/bin/activate
  export WORK_ROOT=$ROOT
  export LIBERO_PLUS_ROOT=$THIRD_PARTY/LIBERO-plus
  export LIBERO_VANILLA_ROOT=$LIBERO_VANILLA_REPO
  export OPENVLA_OFT_ROOT=$OFT_REPO
The launchers take local checkpoint directories (setup/checkpoints/fetch_checkpoints.sh writes
ckpts/openvla_oft_libero_<suite> and ckpts/openvla_oft_plus under WORK_ROOT).
EOF
