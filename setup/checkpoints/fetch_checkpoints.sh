#!/usr/bin/env bash
# Download the public checkpoints into the directory names that the launchers and the
# state-study worklist use, relative to WORK_ROOT, and prefetch the Hugging Face Hub
# repositories the policies resolve at load time, so the evaluations also run with
# HF_HUB_OFFLINE=1 afterwards.
#
#   WORK_ROOT=/path/to/work bash setup/checkpoints/fetch_checkpoints.sh
#
# Every repository is pinned to the Hub commit the study evaluated. Running the script again
# completes an interrupted download: each download is re-run, and files that are already complete
# at the pinned revision are skipped.
#
# Requires huggingface_hub (huggingface-cli) and access to the listed repositories. Hub
# downloads without a local directory go to the Hugging Face cache (HF_HOME if set).
# The SimplerEnv checkpoints are fetched by experiments/simplerenv_horizon/setup_harness.sh.
set -euo pipefail
: "${WORK_ROOT:?set WORK_ROOT}"
mkdir -p "$WORK_ROOT"
cd "$WORK_ROOT"

fetch() {  # fetch <hf repo> <revision> <local dir>
    local repo="$1" revision="$2" dest="$3"
    mkdir -p "$dest"
    huggingface-cli download "$repo" --revision "$revision" --local-dir "$dest" > /dev/null
    printf 'fetched: %s@%s -> %s\n' "$repo" "${revision:0:12}" "$dest"
}

cache() {  # cache <hf repo> <revision> [huggingface-cli download options]
    local repo="$1" revision="$2"; shift 2
    huggingface-cli download "$repo" --revision "$revision" "$@" > /dev/null
    printf 'cached: %s@%s\n' "$repo" "${revision:0:12}"
}

link() {  # link <existing dir> <alias>
    local target="$1" alias="$2"
    mkdir -p "$(dirname "$alias")"
    [[ -e "$alias" ]] || ln -s "$(cd "$(dirname "$target")" && pwd)/$(basename "$target")" "$alias"
}

copy() {  # copy <existing dir> <copy>; the copy's configuration is edited below
    local source="$1" dest="$2"
    if [[ -e "$dest" ]]; then
        printf 'exists: %s\n' "$dest"
        return
    fi
    # Copy under a temporary name first, so an interrupted copy is redone on the next run.
    rm -rf -- "${dest:?}.partial"
    cp -R "$source" "$dest.partial"
    mv "$dest.partial" "$dest"
}

# LIBERO models (LeRobot format).
fetch lerobot/pi0_libero_finetuned_v044   45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f ckpts/pi0
fetch lerobot/pi05_libero_finetuned_v044  dbf8a3f794a9c4297b44f40b752712f50073d945 ckpts/pi05
fetch lerobot/smolvla_libero              31d453f7edd78c839a8bbc39744a292686daf0de ckpts/smolvla
fetch lerobot/smolvla_libero_plus         7bb70aa5bc92b82c9239142775d3a173103567ff ckpts/smolvla_plus
fetch lerobot/VLA-JEPA-LIBERO             cd89d86ae9f2808f798c9662eb37c9baae1f9021 ckpts/vlajepa
fetch lerobot/xvla-libero                 12e8783e996944f5c97e490d37d4c145484ed70a ckpts/xvla
fetch lerobot/MolmoAct2-LIBERO-LeRobot    4820debf9b04a9c9e49bf041f956329cddb5f15a ckpts/molmoact2
fetch zuoxingdong/evo1_libero             515921f4a2c1d3f3ad523721eafa26fdf2af315b ckpts/evo1

# OpenVLA-OFT (its own evaluation route).
fetch moojink/openvla-7b-oft-finetuned-libero-spatial 6d0231af0e48c5985f1ff86908f4674b84bc049b ckpts/openvla_oft_libero_spatial
fetch moojink/openvla-7b-oft-finetuned-libero-object  4c89574e1c538b6c102f43f0526d60a9d3650148 ckpts/openvla_oft_libero_object
fetch moojink/openvla-7b-oft-finetuned-libero-goal    c2d0f9fbbd82674683b397ff923168a12f6a307b ckpts/openvla_oft_libero_goal
fetch moojink/openvla-7b-oft-finetuned-libero-10      95220f9a3421a7ff12d4218e73d09ade830fa9a3 ckpts/openvla_oft_libero_10
fetch sii-research/openvla-7b-oft-finetuned-libero-plus 29b2a126f93dd2c686dd8580da141aba678503c1 ckpts/openvla_oft_plus

# Names used by the state-study and adaptation worklist (experiments/states/worklist).
# pi0 and pi0.5 get their own copies because their preprocessor configuration is edited below;
# the other three are the same directories under a second name.
copy ckpts/pi0          pi0_official_ckpt
copy ckpts/pi05         pi05_libero_ckpt
link ckpts/smolvla      smolvla_official_ckpt
link ckpts/smolvla_plus smolvlap_official_ckpt
link ckpts/vlajepa      vlajepa_official_ckpt

# The state-study environment (LeRobot 0.5.2) loads the pi0/pi0.5 tokenizer from an
# ungated copy of the PaliGemma tokenizer.
python3 - pi0_official_ckpt pi05_libero_ckpt <<'PY'
import json, sys
from pathlib import Path
for root in sys.argv[1:]:
    path = Path(root) / "policy_preprocessor.json"
    config = json.loads(path.read_text())
    changed = 0
    for step in config.get("steps", []):
        step_config = step.get("config", {})
        if "tokenizer_name" in step_config:
            step_config["tokenizer_name"] = "Shangy/extracted_paligemma_pi05"
            changed += 1
    path.write_text(json.dumps(config, indent=2) + "\n")
    print("%s: tokenizer_name set in %d step(s)" % (path, changed))
PY

# Hub repositories resolved at load time: the tokenizer named above, the vision-language
# backbone that SmolVLA's policy constructor loads, and the dataset metadata the demonstration
# recorder checks its schema against.
cache Shangy/extracted_paligemma_pi05              83bbd0852775db899404e496fb4b6d401f2a9e28
cache HuggingFaceTB/SmolVLM2-500M-Video-Instruct  7b375e1b73b11138ff12fe22c8f2822d8fe03467
cache HuggingFaceVLA/libero                       86958911c0f959db2bbbdb107eb3e17c5f9c798e --repo-type dataset --include 'meta/*'

# Directories the state study and the adaptation study write into.
mkdir -p outputs/eval outputs/train outputs/logs lerobot_data
