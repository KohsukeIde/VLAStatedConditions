#!/usr/bin/env bash
# Build the environment for the LeRobot 0.6.0 routes: LIBERO-Plus (instruction studies) and
# vanilla LIBERO (standard-LIBERO execution sweep, suffix test, published parity).
#
# Usage:
#   bash setup_env.sh <root>
#
# <root> becomes WORK_ROOT for the experiments/liberoplus and experiments/standard_libero scripts.
# This script clones LeRobot, LIBERO-Plus and LIBERO at pinned commits, builds a pinned ImageMagick
# (LIBERO-Plus imports Wand unconditionally and many systems do not provide libMagickWand), creates
# the venv, installs the pinned Python dependencies, downloads the LIBERO-Plus assets at a pinned
# revision, writes a LIBERO config for each checkout (so no LIBERO import ever prompts on stdin), and
# runs import checks. Network access is needed. The OpenVLA-OFT routes use a separate environment:
# setup_oft_env.sh, run after this script.
#
# Layout under <root>:
#   third_party/lerobot           LeRobot 0.6.0 (editable install)
#   third_party/LIBERO-plus       LIBERO-Plus fork, assets linked in; LIBERO_PLUS_ROOT
#   third_party/LIBERO-vanilla    upstream LIBERO; LIBERO_VANILLA_ROOT
#   third_party/ImageMagick, third_party/imagemagick-<version>
#   acquisition/                  downloaded archives
#   venvLP/                       the virtual environment
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <root>" >&2
  exit 2
fi

mkdir -p "$1"
ROOT=$(cd "$1" && pwd)
THIRD_PARTY="$ROOT/third_party"
ACQUISITION="$ROOT/acquisition"
VENV="$ROOT/venvLP"

LEROBOT_SHA=30da8e687a6dfc617fcd94afc367ac7071c376ce
LIBEROPLUS_SHA=4976dc30028e805ff8094b55501d532c48fec182
# Upstream LIBERO at the commit the hf-libero package (0.1.x, the LIBERO that LeRobot 0.6.0's
# `libero` extra installs) is packaged from; its bddl_files and init_files are identical to that
# package's, and this checkout also carries the simulation assets in the repository.
LIBERO_VANILLA_SHA=8f1084e3132a39270c3a13ebe37270a43ece2a01
IMAGEMAGICK_SHA=82572afc879b439cbf8c9c6f3a9ac7626adf98fb
IMAGEMAGICK_VERSION=7.1.1-47
LIBEROPLUS_ASSET_REV=dd2bd61b7d9a6fef1abc52d606e983b41886a149

LEROBOT_REPO="$THIRD_PARTY/lerobot"
LIBEROPLUS_REPO="$THIRD_PARTY/LIBERO-plus"
LIBERO_VANILLA_REPO="$THIRD_PARTY/LIBERO-vanilla"
IMAGEMAGICK_REPO="$THIRD_PARTY/ImageMagick"
IMAGEMAGICK_PREFIX="$THIRD_PARTY/imagemagick-$IMAGEMAGICK_VERSION"
PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches"

mkdir -p "$THIRD_PARTY" "$ACQUISITION"

clone_pinned() {
  local url=$1 destination=$2 sha=$3
  if [[ -e "$destination" ]]; then
    [[ -d "$destination/.git" ]] || { echo "ERROR: existing path is not a git checkout: $destination" >&2; exit 3; }
    local actual; actual=$(git -C "$destination" rev-parse HEAD)
    [[ "$actual" == "$sha" ]] || { echo "ERROR: $destination is at $actual, expected $sha" >&2; exit 3; }
    return
  fi
  git clone --no-checkout "$url" "$destination"
  git -C "$destination" checkout --detach "$sha"
}

clone_pinned https://github.com/huggingface/lerobot.git "$LEROBOT_REPO" "$LEROBOT_SHA"
clone_pinned https://github.com/sylvestf/LIBERO-plus.git "$LIBEROPLUS_REPO" "$LIBEROPLUS_SHA"
clone_pinned https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_VANILLA_REPO" "$LIBERO_VANILLA_SHA"
clone_pinned https://github.com/ImageMagick/ImageMagick.git "$IMAGEMAGICK_REPO" "$IMAGEMAGICK_SHA"

# Two upstream fixes recorded in setup/liberoplus_env/patches/env_wrapper.patch: np.float_ was
# removed from recent NumPy, and the fog perturbation built a fixed 256x256 fractal and sliced the
# image out of it, which raises a broadcast error for any render larger than 256. Applied by direct
# string replacement with the system python3 (the venv does not exist yet); the patch file documents
# the same edit as a diff.
python3 - "$LIBEROPLUS_REPO/libero/libero/envs/env_wrapper.py" <<'PY'
import sys
path = sys.argv[1]
src = open(path).read()
old_a = "maparray = np.empty((mapsize, mapsize), dtype=np.float_)"
new_a = "maparray = np.empty((mapsize, mapsize), dtype=np.float64)"
old_b = "    x += c[0] * plasma_fractal(wibbledecay=c[1])[:height_x, :weight_x][..., np.newaxis]\n"
new_b = ("    mapsize = 1\n"
         "    while mapsize < max(height_x, weight_x):\n"
         "        mapsize *= 2\n"
         "    x += c[0] * plasma_fractal(mapsize=mapsize, wibbledecay=c[1])[:height_x, :weight_x][..., np.newaxis]\n")
if old_a in src:
    src = src.replace(old_a, new_a, 1)
if old_b in src:
    src = src.replace(old_b, new_b, 1)
open(path, "w").write(src)
PY

# LIBERO-Plus imports Wand unconditionally; build a pinned, minimal shared-library ImageMagick
# prefix under the run root rather than depending on a system package.
build_imagemagick() {
  local version_line
  if [[ -x "$IMAGEMAGICK_PREFIX/bin/magick" ]]; then
    version_line=$("$IMAGEMAGICK_PREFIX/bin/magick" -version | sed -n '1p')
    case "$version_line" in "Version: ImageMagick $IMAGEMAGICK_VERSION "*) return ;; esac
    echo "ERROR: unexpected ImageMagick at $IMAGEMAGICK_PREFIX: $version_line" >&2; exit 7
  fi
  [[ -e "$IMAGEMAGICK_PREFIX" ]] && { echo "ERROR: partial ImageMagick prefix exists: $IMAGEMAGICK_PREFIX" >&2; exit 7; }
  for command in gcc make; do
    command -v "$command" >/dev/null 2>&1 || { echo "ERROR: ImageMagick build requires $command" >&2; exit 7; }
  done
  local build_root install_root staged_prefix
  build_root=$(mktemp -d "$ACQUISITION/imagemagick-build.XXXXXX")
  install_root=$(mktemp -d "$ACQUISITION/imagemagick-install.XXXXXX")
  staged_prefix="$install_root$IMAGEMAGICK_PREFIX"
  (
    trap 'rm -rf -- "$build_root" "$install_root"' EXIT
    cd "$build_root"
    "$IMAGEMAGICK_REPO/configure" --prefix="$IMAGEMAGICK_PREFIX" --disable-static --enable-shared \
      --disable-openmp --without-perl --without-x --without-gslib --without-fftw --without-djvu \
      --without-raqm --without-heic --without-jpeg --without-lcms --without-openjp2 --without-openexr \
      --without-pango --without-raw --without-tiff --without-webp --without-xml
    make -j "${BUILD_JOBS:-2}"
    make DESTDIR="$install_root" install
    [[ -x "$staged_prefix/bin/magick" ]]
    mv "$staged_prefix" "$IMAGEMAGICK_PREFIX"
  )
}
build_imagemagick

[[ -d "$VENV" ]] || python3 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e "$LEROBOT_REPO[evaluation,libero,pi]"
python -m pip install "robosuite==1.4.0" "bddl==1.0.1" "easydict==1.13" "mujoco==3.7.0" \
  "matplotlib==3.10.8" "Wand==0.6.13" "scikit-image==0.25.2" "gym==0.26.2"

# robosuite 1.4.0 hard-codes a shared /tmp/robosuite.log; disable only its file handler.
python - <<'PY'
from importlib.metadata import distribution
from pathlib import Path
path = Path(distribution("robosuite").locate_file("robosuite/macros.py"))
old, new = 'FILE_LOGGING_LEVEL = "DEBUG"', "FILE_LOGGING_LEVEL = None"
text = path.read_text()
if old in text:
    path.write_text(text.replace(old, new, 1))
elif new not in text:
    raise SystemExit(f"unexpected robosuite logging macro in {path}")
PY

# robosuite's off-screen renderer double-frees a stale GL context under LIBERO's hard_reset=True
# reset pattern; see setup/liberoplus_env/patches/patch_robosuite_egl.py.
python "$PATCH_DIR/patch_robosuite_egl.py" \
  "$(python -c 'from importlib.metadata import distribution; print(distribution("robosuite").locate_file("robosuite/utils/binding_utils.py"))')"

python -m pip check
# The LIBERO trees are selected through PYTHONPATH, one at a time; the packaged copy that LeRobot's
# `libero` extra installs would shadow them.
python -m pip uninstall -y hf-libero || true

# Set MAGICK_HOME before any Python import in this venv.
MAGICK_PTH=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"] + "/liberoplus_magick.pth")')
python - "$MAGICK_PTH" "$IMAGEMAGICK_PREFIX" <<'PY'
from pathlib import Path
import sys
output, prefix = Path(sys.argv[1]), str(Path(sys.argv[2]).resolve())
output.write_text(f'import os; os.environ["MAGICK_HOME"] = {prefix!r}\n')
PY

# Download the LIBERO-Plus assets at a pinned revision.
python - "$ACQUISITION" "$LIBEROPLUS_ASSET_REV" <<'PY'
from pathlib import Path
import sys
from huggingface_hub import hf_hub_download
root, revision = Path(sys.argv[1]), sys.argv[2]
root.mkdir(parents=True, exist_ok=True)
hf_hub_download(repo_id="Sylvest/LIBERO-plus", repo_type="dataset", revision=revision,
                filename="assets.zip", local_dir=root / "LIBERO-plus-assets")
PY

PACKAGE="$LIBEROPLUS_REPO/libero/libero"
ASSET_ZIP="$ACQUISITION/LIBERO-plus-assets/assets.zip"
ASSET_EXTRACT="$ACQUISITION/LIBERO-plus-assets/extracted-$LIBEROPLUS_ASSET_REV"
if [[ ! -d "$ASSET_EXTRACT" ]]; then
  mkdir -p "$ASSET_EXTRACT"
  unzip -q "$ASSET_ZIP" -d "$ASSET_EXTRACT"
fi
ASSET_SOURCE=$(find "$ASSET_EXTRACT" -type d -name assets -print -quit)
[[ -n "$ASSET_SOURCE" ]] || { echo "ERROR: assets.zip did not contain an assets directory" >&2; exit 5; }
[[ -e "$PACKAGE/assets" || -L "$PACKAGE/assets" ]] || ln -s "$ASSET_SOURCE" "$PACKAGE/assets"

# LIBERO reads its paths from $LIBERO_CONFIG_PATH/config.yaml and prompts on stdin when the file is
# missing. Write one config per checkout, inside the checkout, with the keys LIBERO expects. The
# launchers default LIBERO_CONFIG_PATH to <checkout>/.libero_config.
write_libero_config() {
  local checkout=$1 config="$1/.libero_config"
  mkdir -p "$config"
  printf 'assets: "%s"\nbddl_files: "%s"\nbenchmark_root: "%s"\ndatasets: "%s"\ninit_states: "%s"\n' \
    "$checkout/libero/libero/assets" "$checkout/libero/libero/bddl_files" "$checkout/libero/libero" \
    "$checkout/libero/datasets" "$checkout/libero/libero/init_files" > "$config/config.yaml"
}
write_libero_config "$LIBEROPLUS_REPO"
write_libero_config "$LIBERO_VANILLA_REPO"

# Import checks, one per tree.
PYTHONPATH="$LIBEROPLUS_REPO${PYTHONPATH:+:$PYTHONPATH}" LIBERO_CONFIG_PATH="$LIBEROPLUS_REPO/.libero_config" \
  python -c 'import importlib.metadata, libero.libero, robosuite; from libero.libero import benchmark; print("LIBERO-Plus", importlib.metadata.version("lerobot"), libero.libero.__file__, robosuite.__version__, sorted(benchmark.get_benchmark_dict()))' </dev/null
PYTHONPATH="$LIBERO_VANILLA_REPO${PYTHONPATH:+:$PYTHONPATH}" LIBERO_CONFIG_PATH="$LIBERO_VANILLA_REPO/.libero_config" \
  python -c 'import libero.libero; from libero.libero import benchmark, get_libero_path; import os; assert os.path.isdir(get_libero_path("init_states")) and os.path.isdir(get_libero_path("bddl_files")) and os.path.isdir(get_libero_path("assets")); print("LIBERO", libero.libero.__file__, benchmark.get_benchmark_dict()["libero_object"]().n_tasks, "tasks")' </dev/null

cat <<EOF
SETUP_PASS venvLP=$VENV

Before running the experiments/liberoplus and experiments/standard_libero scripts:
  source $VENV/bin/activate
  export WORK_ROOT=$ROOT
  export LIBERO_PLUS_ROOT=$LIBEROPLUS_REPO
  export LIBERO_VANILLA_ROOT=$LIBERO_VANILLA_REPO
Then fetch the checkpoints: WORK_ROOT=$ROOT bash setup/checkpoints/fetch_checkpoints.sh
For the OpenVLA-OFT routes: bash setup/liberoplus_env/setup_oft_env.sh $ROOT
EOF
