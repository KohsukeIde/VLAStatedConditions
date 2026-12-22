#!/usr/bin/env bash
# One-time setup for the SimplerEnv horizon sweep (run_horizon_sweep.sh), on a machine with
# network access: the Ai2 vla-evaluation-harness, two ManiSkill2_real2sim trees (stock and
# X-VLA-patched), a Python 3.10 SimplerEnv/SAPIEN environment with the harness installed on top,
# two Python 3.11 policy-server venvs, and every Hugging Face repository the three policy servers
# load. Every step is idempotent: a step whose result exists at the pinned revision is skipped, so
# the script can be rerun after a failure.
#
#   WORK_ROOT=/path/to/build bash setup_harness.sh
#   source /path/to/build/simplerenv_env.sh      # then run_horizon_sweep.sh
#
# Variables:
#   WORK_ROOT   build directory (required); everything below is created under it
#   HF_HOME     Hugging Face cache for the checkpoints (default: ~/.cache/huggingface); export the
#               same value when running the sweep
#   UV          the uv executable (default: uv on PATH). uv creates the Python 3.10 and 3.11
#               interpreters; without uv, PYTHON310 and PYTHON311 must name interpreters of those
#               versions and venv + pip are used instead.
#   PYTHON310, PYTHON311   interpreters to use when uv is absent
#
# Pins (what the reported runs used):
#   harness              v0.5.0 = 4aeb4369640e8019d46af9534ce9b957e486ad38
#   ManiSkill2_real2sim  ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682 (the harness's own pin)
#   SimplerEnv           06accaca93535902d408da4855f21cece12bceb7 (the harness's image pins
#                        4ab7178e83e84ee06894034ec6dbf9e7aad1e882; the two commits differ only in
#                        the README)
#   SAPIEN               2.2.2 (a dependency of ManiSkill2_real2sim); numpy 1.24.4 must win on
#                        sys.path over any newer numpy the harness pulls in transitively
#   X-VLA                2toINF/X-VLA-WidowX at 8d7ea1aaa948665d44129a3ff488629b955fc0f9,
#                        2toINF/X-VLA-Google-Robot; transformers 4.51.3 in the policy venv
#   DB-CogACT            Dexmal/simpler-db-cogact with dexbotic from
#                        github.com/MilkClouds/dexbotic at 42f72859dfe48bb4c30a09ab151a018c2ca0700a;
#                        its config.json also names Qwen/Qwen2.5-7B (config and tokenizer files
#                        only) and openai/clip-vit-large-patch14-336, which are fetched here too
# Disk: about 25 GB for the checkpoints plus the three environments.

set -euo pipefail

: "${WORK_ROOT:?set WORK_ROOT to a build directory}"
mkdir -p "$WORK_ROOT"
WORK_ROOT=$(cd "$WORK_ROOT" && pwd)
[ -n "${HF_HOME:-}" ] && export HF_HOME

HARNESS_SHA=4aeb4369640e8019d46af9534ce9b957e486ad38
MS2R2S_SHA=ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682
SIMPLER_ENV_SHA=06accaca93535902d408da4855f21cece12bceb7
DEXBOTIC_SHA=42f72859dfe48bb4c30a09ab151a018c2ca0700a
XVLA_WIDOWX_REV=8d7ea1aaa948665d44129a3ff488629b955fc0f9
XVLA_GOOGLE_REV=afaad7ac52e483629e688f0c9c681cc58472d130
DBCOGACT_REV=32885fa2b21443605884aafe10faf65adbe5a052
QWEN25_7B_REV=d149729398750b98c0af14eb82c78cfe92750796
CLIP_L336_REV=ce19dc912ca5cd21c8a653c79e251e808ccabcd1

HARNESS_ROOT="$WORK_ROOT/vla-evaluation-harness"
MS2R2S_STOCK="$WORK_ROOT/ms2r2s_stock"
MS2R2S_XVLA="$WORK_ROOT/ms2r2s_xvla"
SIMPLER_ENV_SRC="$WORK_ROOT/SimplerEnv"
SIM_ENV="$WORK_ROOT/envs/simpler_env_py310"
SIM_ENV_PYTHON="$SIM_ENV/bin/python"
VENV_XVLA="$WORK_ROOT/venv_xvla"
VENV_DBCOGACT="$WORK_ROOT/venv_dbcogact"
UV="${UV:-uv}"
HAVE_UV=0; command -v "$UV" >/dev/null 2>&1 && HAVE_UV=1

clone_pinned() {  # clone_pinned <url> <destination> <sha>
  local url=$1 destination=$2 sha=$3 actual
  if [[ -d "$destination/.git" ]]; then
    actual=$(git -C "$destination" rev-parse HEAD)
    [[ "$actual" == "$sha" ]] || { echo "ERROR: $destination is at $actual, expected $sha" >&2; exit 3; }
    echo "have $destination at $sha"
    return
  fi
  [[ -e "$destination" ]] && { echo "ERROR: $destination exists and is not a git checkout" >&2; exit 3; }
  git clone --no-checkout "$url" "$destination"
  git -C "$destination" checkout --detach "$sha"
}

make_venv() {  # make_venv <destination> <python version, e.g. 3.10>
  local destination=$1 version=$2
  if [[ -x "$destination/bin/python" ]]; then
    echo "have venv $destination"
    return
  fi
  if [[ "$HAVE_UV" == 1 ]]; then
    "$UV" venv --python "$version" "$destination"
  else
    local interpreter_var="PYTHON${version/./}" interpreter
    interpreter="${!interpreter_var:-python$version}"
    command -v "$interpreter" >/dev/null 2>&1 || { echo "ERROR: no uv on PATH and $interpreter not found; set $interpreter_var" >&2; exit 4; }
    "$interpreter" -m venv "$destination"
    "$destination/bin/python" -m pip install --upgrade pip
  fi
}

install() {  # install <venv> <pip arguments...>; BUILD_CONSTRAINTS may name a constraints file
  local venv=$1; shift
  if [[ "$HAVE_UV" == 1 ]]; then
    "$UV" pip install --python "$venv/bin/python" ${BUILD_CONSTRAINTS:+--build-constraints "$BUILD_CONSTRAINTS"} "$@"
  else
    PIP_CONSTRAINT="${BUILD_CONSTRAINTS:-}" "$venv/bin/python" -m pip install "$@"
  fi
}

prefetch() {  # prefetch <venv> <repo> [revision] [allow pattern...]
  local venv=$1 repo=$2 revision=${3:-}; shift 3 2>/dev/null || shift $#
  "$venv/bin/python" - "$repo" "$revision" "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, revision, patterns = sys.argv[1], sys.argv[2] or None, sys.argv[3:] or None
path = snapshot_download(repo, revision=revision, allow_patterns=patterns)
print("have", repo, "at", path)
PY
}

echo "== 1. harness, pinned =="
clone_pinned https://github.com/allenai/vla-evaluation-harness.git "$HARNESS_ROOT" "$HARNESS_SHA"

echo "== 2. simulator sources, pinned =="
clone_pinned https://github.com/simpler-env/ManiSkill2_real2sim.git "$MS2R2S_STOCK" "$MS2R2S_SHA"
clone_pinned https://github.com/simpler-env/SimplerEnv.git "$SIMPLER_ENV_SRC" "$SIMPLER_ENV_SHA"

echo "== 3. Python 3.10 SimplerEnv/SAPIEN environment with the harness installed =="
make_venv "$SIM_ENV" 3.10
if ! "$SIM_ENV_PYTHON" -c "import sapien, simpler_env, vla_eval, numpy; assert sapien.__version__ == '2.2.2' and numpy.__version__ == '1.24.4'" 2>/dev/null; then
  # sapien imports pkg_resources, removed from setuptools >= 70; ruckig's build needs
  # scikit-build-core < 0.10 (the harness's own Dockerfile.simpler carries both constraints).
  CONSTRAINTS="$WORK_ROOT/build-constraints.txt"
  printf 'scikit-build-core<0.10\n' > "$CONSTRAINTS"
  install "$SIM_ENV" "setuptools<70" wheel
  BUILD_CONSTRAINTS="$CONSTRAINTS" install "$SIM_ENV" -e "$MS2R2S_STOCK"
  install "$SIM_ENV" -e "$SIMPLER_ENV_SRC"
  install "$SIM_ENV" matplotlib mediapy omegaconf hydra-core "opencv-python==4.12.0.88"
  install "$SIM_ENV" -e "$HARNESS_ROOT"
  # Last, so that it wins over any numpy 2 a dependency above pulled in: SAPIEN and the inverse
  # kinematics solver need numpy 1.24.
  install "$SIM_ENV" "numpy==1.24.4"
fi
"$SIM_ENV_PYTHON" -c "import sapien, numpy, simpler_env, vla_eval; print('sapien', sapien.__version__, 'numpy', numpy.__version__, 'vla_eval', vla_eval.__file__)"

echo "== 4. X-VLA-patched simulator tree =="
# The harness's docker/Dockerfile.simpler_xvla applies these to the pinned tree; its built image is
# not public, so the same steps are applied to a copy of the stock checkout.
if [[ ! -f "$MS2R2S_XVLA/.xvla_patched" ]]; then
  rm -rf "$MS2R2S_XVLA"
  cp -a "$MS2R2S_STOCK" "$MS2R2S_XVLA"
  ( cd "$MS2R2S_XVLA"
    patch -p1 < "$HARNESS_ROOT/docker/xvla_absolute_ee.patch"
    "$SIM_ENV_PYTHON" "$HARNESS_ROOT/docker/xvla_sink_camera.py"
    "$SIM_ENV_PYTHON" "$HARNESS_ROOT/docker/xvla_google_robot_patch.py"
    sed -i.bak 's/arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/arm_pd_ee_base_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner/g' \
      mani_skill2_real2sim/envs/custom_scenes/{move_near,open_drawer,grasp_single}_in_scene.py
    sed -i.bak 's/kwargs\.update(self\._setup_prepackaged_env_init_config())/prepackaged = self._setup_prepackaged_env_init_config()\n            for _k, _v in prepackaged.items():\n                kwargs.setdefault(_k, _v)/' \
      mani_skill2_real2sim/envs/custom_scenes/{move_near,put_on,open_drawer,grasp_single}_in_scene.py
    rm -f mani_skill2_real2sim/envs/custom_scenes/*.bak
    touch .xvla_patched )
fi
# The patched tree registers the X-VLA controller; the stock tree does not. Both checks run with
# the environment's python and the tree first on PYTHONPATH, as run_horizon_sweep.sh does.
for pair in "$MS2R2S_XVLA:True" "$MS2R2S_STOCK:False"; do
  PYTHONPATH="${pair%:*}:$HARNESS_ROOT" "$SIM_ENV_PYTHON" -c "
import sys
import mani_skill2_real2sim as m
from mani_skill2_real2sim.agents.configs.widowx.defaults import WidowXDefaultConfig
have = 'arm_pd_ee_target_base_pose_gripper_pd_joint_pos' in WidowXDefaultConfig().controllers
assert have == ${pair##*:}, (m.__file__, have)
print('simulator tree', m.__file__, 'xvla controller:', have)"
done

echo "== 5. X-VLA policy-server venv and checkpoints =="
make_venv "$VENV_XVLA" 3.11
"$VENV_XVLA/bin/python" -c "import vla_eval, torch, transformers" 2>/dev/null || \
  install "$VENV_XVLA" -e "$HARNESS_ROOT" "torch>=2.2" "transformers==4.51.3" "numpy>=1.24" pillow \
    opencv-python-headless fastapi json-numpy uvicorn einops timm huggingface_hub
prefetch "$VENV_XVLA" 2toINF/X-VLA-WidowX "$XVLA_WIDOWX_REV"
prefetch "$VENV_XVLA" 2toINF/X-VLA-Google-Robot "$XVLA_GOOGLE_REV"

echo "== 6. DB-CogACT policy-server venv and checkpoints =="
make_venv "$VENV_DBCOGACT" 3.11
"$VENV_DBCOGACT/bin/python" -c "import vla_eval, torch, transformers, dexbotic, diffusers" 2>/dev/null || \
  install "$VENV_DBCOGACT" -e "$HARNESS_ROOT" "torch>=2.0" "transformers>=4.40,<5" accelerate einops timm \
    sentencepiece diffusers "numpy>=1.24" pillow opencv-python-headless fastapi json-numpy uvicorn huggingface_hub \
    "dexbotic @ git+https://github.com/MilkClouds/dexbotic.git@$DEXBOTIC_SHA"
prefetch "$VENV_DBCOGACT" Dexmal/simpler-db-cogact "$DBCOGACT_REV"
# Named by the checkpoint's config.json as llm_config and mm_vision_tower; the LLM weights live in
# the checkpoint, so Qwen2.5-7B needs its config and tokenizer files only.
prefetch "$VENV_DBCOGACT" Qwen/Qwen2.5-7B "$QWEN25_7B_REV" "*.json" "*.txt" "*.model"
prefetch "$VENV_DBCOGACT" openai/clip-vit-large-patch14-336 "$CLIP_L336_REV"

ENV_FILE="$WORK_ROOT/simplerenv_env.sh"
cat > "$ENV_FILE" <<EOF
# Written by setup_harness.sh; source before run_horizon_sweep.sh.
export HARNESS_ROOT=$HARNESS_ROOT
export SIM_ENV_PYTHON=$SIM_ENV_PYTHON
export MS2R2S_XVLA=$MS2R2S_XVLA
export MS2R2S_STOCK=$MS2R2S_STOCK
export VENV_XVLA=$VENV_XVLA
export VENV_DBCOGACT=$VENV_DBCOGACT
${HF_HOME:+export HF_HOME=$HF_HOME}
EOF
echo
echo "Setup complete. Variables written to $ENV_FILE:"
cat "$ENV_FILE"
echo "Then: OUTPUT_ROOT=<where results/ and logs/ should go> bash run_horizon_sweep.sh"
