#!/usr/bin/env bash
# Launcher for the SimplerEnv execution-horizon sweep through the Ai2 vla-evaluation-harness
# (v0.5.0, commit 4aeb4369640e8019d46af9534ce9b957e486ad38). "Horizon" is the policy server's
# --args.chunk_size: the number of actions the policy commits to open-loop before its next
# observation.
#
# Three (policy, benchmark) configurations, each swept over the chunk sizes below. The default of
# each is its harness model-server config's own chunk_size; the sweep only overrides that value.
#   xvla_wx  (X-VLA on WidowX/Bridge visual matching, 4 tasks)          chunk 5, 10, 30 (default 30)
#   xvla_gr  (X-VLA on Google Robot visual matching, 6 tasks)           chunk 5, 10, 30 (default 10)
#   dbcogact (DB-CogACT on WidowX/Bridge visual matching, 4 tasks)      chunk 1, 5, 10  (default 5)
# Every cell is 24 episodes per task, one shard, the harness's own success rule.
#
#   source "$WORK_ROOT/simplerenv_env.sh"      # written by setup_harness.sh
#   OUTPUT_ROOT=/path/to/output bash run_horizon_sweep.sh
#   python3 aggregate_horizon.py --output-root "$OUTPUT_ROOT" -o horizon.json --summary
#
# Required variables (setup_harness.sh writes them to $WORK_ROOT/simplerenv_env.sh):
#   HARNESS_ROOT     the vla-evaluation-harness checkout (tag v0.5.0)
#   SIM_ENV_PYTHON   python of the Python 3.10 SimplerEnv/SAPIEN environment with the harness installed
#   MS2R2S_XVLA      the X-VLA-patched ManiSkill2_real2sim tree
#   MS2R2S_STOCK     the stock ManiSkill2_real2sim tree
#   VENV_XVLA        the X-VLA policy-server venv (Python 3.11)
#   VENV_DBCOGACT    the DB-CogACT policy-server venv (Python 3.11, dexbotic)
#   OUTPUT_ROOT      receives results/<policy>_<bench>_c<chunk>/ (the harness output of each cell)
#                    and logs/<policy>_<bench>_c<chunk>/{model_server.log,benchmark.log}
# Optional:
#   HF_HOME                 Hugging Face cache holding the checkpoints setup_harness.sh fetched
#                           (default: the huggingface_hub default, ~/.cache/huggingface)
#   HF_HUB_OFFLINE          not set by this script; set it yourself to forbid downloads
#   CUDA_VISIBLE_DEVICES    the GPU for both the policy server and the simulator (default: all visible)
#   VK_ICD_FILENAMES, VK_DRIVER_FILES   the Vulkan ICD SAPIEN renders with. When unset, the NVIDIA
#                           ICD is used if /usr/share/vulkan/icd.d/nvidia_icd.json or
#                           /etc/vulkan/icd.d/nvidia_icd.json exists; otherwise the loader enumerates.
#   XDG_RUNTIME_DIR         must be a writable directory (default: $OUTPUT_ROOT/runtime)
#   PORT_BASE               first port for the policy server (default 9000; a random offset is added)
#   SEED                    passed to the harness as --param seed=SEED (default: the harness default)
#   ONLY                    space-separated cell tags to run, e.g. "xvla_wx_wx_c5 dbcogact_wx_c1"
#   DRY_RUN=1               print each cell's commands and status without running anything
# A cell whose results directory already holds every task's *_aggregate.json is skipped.
#
# The simulator-tree check before every cell matters: using the wrong ManiSkill2_real2sim tree
# silently changes the result. The X-VLA patch set moves the eggplant task's sink camera and
# registers a WidowX/Google-Robot controller that does not exist in the stock tree, so an X-VLA
# server given the stock tree either errors or falls back to an uncontrolled policy, and a
# non-X-VLA policy given the patched tree gets X-VLA's camera alignment for free (worth about 30
# points on the eggplant task).

set -euo pipefail

: "${HARNESS_ROOT:?path to the vla-evaluation-harness checkout (tag v0.5.0)}"
: "${SIM_ENV_PYTHON:?python of the Python-3.10 SimplerEnv/SAPIEN environment with the harness installed}"
: "${MS2R2S_XVLA:?path to the X-VLA-patched ManiSkill2_real2sim tree}"
: "${MS2R2S_STOCK:?path to the stock (unpatched) ManiSkill2_real2sim tree}"
: "${VENV_XVLA:?path to the X-VLA policy-server venv (Python 3.11)}"
: "${VENV_DBCOGACT:?path to the DB-CogACT policy-server venv (Python 3.11, dexbotic)}"
: "${OUTPUT_ROOT:?directory to write results/ and logs/ into}"
DRY_RUN="${DRY_RUN:-0}"

[ -n "${HF_HOME:-}" ] && export HF_HOME
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
: "${VK_LOADER_LAYERS_DISABLE:=*}"
export VK_LOADER_LAYERS_DISABLE
if [ -z "${VK_ICD_FILENAMES:-}" ] && [ -z "${VK_DRIVER_FILES:-}" ]; then
  for icd in /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json; do
    if [ -f "$icd" ]; then
      export VK_ICD_FILENAMES="$icd" VK_DRIVER_FILES="$icd"
      break
    fi
  done
fi
echo "Vulkan ICD: ${VK_ICD_FILENAMES:-<loader default>}"
: "${XDG_RUNTIME_DIR:=$OUTPUT_ROOT/runtime}"
export XDG_RUNTIME_DIR
: "${PORT_BASE:=9000}"
: "${SEED:=}"
: "${ONLY:=}"

if [ "$DRY_RUN" != 1 ]; then
  mkdir -p "$OUTPUT_ROOT/results" "$OUTPUT_ROOT/logs" "$XDG_RUNTIME_DIR"
  chmod 700 "$XDG_RUNTIME_DIR"
fi

# The intended simulator tree is the one that loads. Cheap because it only imports and inspects
# the controller registry; it does not touch the GPU.
check_simulator_tree() {
  local ms2_path=$1 want_patched=$2
  PYTHONPATH="$ms2_path:$HARNESS_ROOT" "$SIM_ENV_PYTHON" -c "
import sys
import mani_skill2_real2sim as m
from mani_skill2_real2sim.agents.configs.widowx.defaults import WidowXDefaultConfig
have = 'arm_pd_ee_target_base_pose_gripper_pd_joint_pos' in WidowXDefaultConfig().controllers
want = $want_patched
print('ms2r2s from', m.__file__)
print('xvla controller present:', have, '| expected:', want)
sys.exit(0 if have == want else 1)"
}

expected_tasks() {
  case "$1" in wx) echo 4 ;; gr_vm) echo 6 ;; esac
}

cell_done() {
  local out=$1 bench=$2 n
  n=$(find "$out" -maxdepth 1 -name 'SimplerEnvBenchmark_*_aggregate.json' 2>/dev/null | wc -l | tr -d ' ')
  [ "$n" -ge "$(expected_tasks "$bench")" ]
}

run_cell() {
  local policy=$1 bench=$2 chunk=$3
  local tag="${policy}_${bench}_c${chunk}"
  if [ -n "$ONLY" ]; then
    case " $ONLY " in *" $tag "*) ;; *) return 0 ;; esac
  fi
  local out="$OUTPUT_ROOT/results/$tag"
  local log="$OUTPUT_ROOT/logs/$tag"
  local port=$(( PORT_BASE + RANDOM % 20000 ))

  local venv script ms2 patched cfg
  local -a sargs
  case "$policy" in
    xvla_wx)
      venv=$VENV_XVLA; script=src/vla_eval/model_servers/xvla.py; ms2=$MS2R2S_XVLA; patched=True
      sargs=(--args.model_path=2toINF/X-VLA-WidowX --args.benchmark_profile=simpler_widowx
             --args.domain_id=0 --args.chunk_size="$chunk" --args.denoising_steps=10
             --args.euler_offset=0,1.5707963,0) ;;
    xvla_gr)
      venv=$VENV_XVLA; script=src/vla_eval/model_servers/xvla.py; ms2=$MS2R2S_XVLA; patched=True
      sargs=(--args.model_path=2toINF/X-VLA-Google-Robot --args.benchmark_profile=simpler
             --args.domain_id=1 --args.chunk_size="$chunk" --args.denoising_steps=10
             --args.euler_offset=0,0,0) ;;
    dbcogact)
      venv=$VENV_DBCOGACT; script=src/vla_eval/model_servers/dexbotic/cogact.py
      ms2=$MS2R2S_STOCK; patched=False
      sargs=(--args.model_path=Dexmal/simpler-db-cogact --args.chunk_size="$chunk"
             --args.use_text_template=true) ;;
    *) echo "unknown policy $policy" >&2; return 2 ;;
  esac
  case "$bench" in
    wx)    cfg=configs/benchmarks/simpler/widowx_vm.yaml ;;
    gr_vm) cfg=configs/benchmarks/simpler/google_robot_vm.yaml ;;
    *) echo "unknown bench $bench" >&2; return 2 ;;
  esac
  local -a params=()
  [ -n "$SEED" ] && params=(--param "seed=$SEED")
  local -a bench_cmd=("$SIM_ENV_PYTHON" -m vla_eval.cli.main run --no-docker --yes -v --config "$cfg"
                      --server-url "ws://localhost:$port" "${params[@]+${params[@]}}" --output-dir "$out")

  if cell_done "$out" "$bench"; then
    echo "done $tag: $out holds every task's aggregate"
    return 0
  fi
  if [ "$DRY_RUN" = 1 ]; then
    echo "run  $tag (simulator tree: $ms2)"
    printf '     server:   cd %q && %q %q' "$HARNESS_ROOT" "$venv/bin/python" "$script"; printf ' %q' "${sargs[@]}" "--port=$port"; printf '\n'
    printf '     bench:    PYTHONPATH=%q' "$ms2:$HARNESS_ROOT"; printf ' %q' "${bench_cmd[@]}"; printf '\n'
    return 0
  fi
  mkdir -p "$out" "$log"

  echo "=== $tag: simulator tree check ($ms2) ==="
  check_simulator_tree "$ms2" "$patched"

  echo "=== $tag: model server (port $port) ==="
  ( cd "$HARNESS_ROOT" && "$venv/bin/python" "$script" "${sargs[@]}" --port="$port" \
      >"$log/model_server.log" 2>&1 ) &
  local server_pid=$!
  trap 'kill $server_pid 2>/dev/null || true' RETURN

  local ready=0
  for _ in $(seq 1 240); do
    curl -sf --max-time 3 "http://localhost:$port/health" >/dev/null 2>&1 && { ready=1; break; }
    kill -0 "$server_pid" 2>/dev/null || break
    sleep 10
  done
  if [[ "$ready" != 1 ]]; then
    echo "server for $tag never became ready" >&2
    tail -n 60 "$log/model_server.log" >&2 || true
    kill "$server_pid" 2>/dev/null || true
    return 1
  fi

  echo "=== $tag: benchmark ($cfg, chunk_size=$chunk) ==="
  PYTHONPATH="$ms2:$HARNESS_ROOT" "${bench_cmd[@]}" 2>&1 | tee "$log/benchmark.log"
  local rc=${PIPESTATUS[0]}
  kill "$server_pid" 2>/dev/null || true
  trap - RETURN
  echo "=== $tag: benchmark exit rc=$rc, output in $out ==="
  return "$rc"
}

# The full horizon sweep: (policy, bench) x chunk sizes.
for chunk in 5 10 30; do run_cell xvla_wx  wx    "$chunk"; done
for chunk in 5 10 30; do run_cell xvla_gr  gr_vm "$chunk"; done
for chunk in 1 5 10;  do run_cell dbcogact wx    "$chunk"; done

echo "sweep complete; aggregate with: python3 $(dirname "$0")/aggregate_horizon.py --output-root $OUTPUT_ROOT -o horizon.json --summary"
