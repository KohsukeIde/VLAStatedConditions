# Environments and checkpoints

Every command runs from a working directory `WORK_ROOT` that holds the checkpoints and receives the outputs; `REPO` is the path of this repository. Every evaluation on standard LIBERO runs each task's 50 initial states once, in a fixed order, so that two settings of a condition are compared on the same initial states.

## Environments

Nothing is forced offline: tokenizers and backbones that are not inside a checkpoint directory are fetched from the Hugging Face Hub on first use, and `setup/checkpoints/fetch_checkpoints.sh` caches them in advance. Set `HF_HUB_OFFLINE=1` yourself once the cache is complete.

**LeRobot 0.5.2** (initial-state study and adaptation). Python 3.12.9, LeRobot 0.5.2, `hf-libero>=0.1.4,<0.2.0`, robosuite 1.4.0, MuJoCo 3.3.0, NumPy 2.2.6, `MUJOCO_GL=egl`. Copy the LIBERO assets from the Hugging Face dataset `lerobot/libero-assets` into the installed package's asset directory with `cp -rL`, then add the object-translation hook to LeRobot's LIBERO environment:

```bash
python setup/lerobot_state/patch_libero.py "$(python -c 'import lerobot.envs.libero as m; print(m.__file__)')"
```

The hook is inactive unless `RS_DX` or `RS_DY` is set; `RS_TASK` and `RS_IDX` select the task and the index of the moved object.

**LeRobot 0.6.0 with LIBERO-Plus and LIBERO** (LIBERO-Plus studies, suffix test, execution sweep, LIBERO-Goal, π0.5 parity). `bash setup/liberoplus_env/setup_env.sh <root>` builds `<root>/venvLP`: LeRobot v0.6.0 at `30da8e687a6dfc617fcd94afc367ac7071c376ce` (editable), LIBERO-Plus at `4976dc30028e805ff8094b55501d532c48fec182` with the `Sylvest/LIBERO-plus` assets at `dd2bd61b7d9a6fef1abc52d606e983b41886a149`, [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) at `8f1084e3132a39270c3a13ebe37270a43ece2a01` in `<root>/third_party/LIBERO-vanilla`, ImageMagick 7.1.1-47, robosuite 1.4.0, MuJoCo 3.7.0, bddl 1.0.1, Wand 0.6.13 and gym 0.26.2. It applies the two rendering fixes in `setup/liberoplus_env/patches/`, writes a LIBERO configuration into both checkouts, and prints `WORK_ROOT`, `LIBERO_PLUS_ROOT` and `LIBERO_VANILLA_ROOT`.

**OpenVLA-OFT.** `bash setup/liberoplus_env/setup_oft_env.sh <root>` builds `<root>/venvOFT` with [openvla-oft](https://github.com/moojink/openvla-oft) at `e4287e94541f459edc4feabc4e181f537cd569a8` and prints `OPENVLA_OFT_ROOT`.

**SimplerEnv.** `experiments/simplerenv_horizon/setup_harness.sh` builds the execution-sweep environment (see that section). The real-robot study uses the versions in `experiments/simplerenv_real_robot/environment/simplerenv_versions.env`.

## Checkpoints

```bash
WORK_ROOT=/path/to/work bash setup/checkpoints/fetch_checkpoints.sh
```

The fetch scripts pin each repository to the Hub commit the study evaluated (first 12 characters below).

| Model | Checkpoint | Revision |
|---|---|---|
| π0 | `lerobot/pi0_libero_finetuned_v044` | `45dcc8fc0e02` |
| π0.5 | `lerobot/pi05_libero_finetuned_v044` | `dbf8a3f794a9` |
| SmolVLA | `lerobot/smolvla_libero` | `31d453f7edd7` |
| SmolVLA+ | `lerobot/smolvla_libero_plus` | `7bb70aa5bc92` |
| X-VLA | `lerobot/xvla-libero` | `12e8783e9969` |
| VLA-JEPA (reference) | `lerobot/VLA-JEPA-LIBERO` | `cd89d86ae9f2` |
| MolmoAct2 | `lerobot/MolmoAct2-LIBERO-LeRobot` | `4820debf9b04` |
| EVO-1 | `zuoxingdong/evo1_libero` | `515921f4a2c1` |
| OpenVLA-OFT | `moojink/openvla-7b-oft-finetuned-libero-{spatial,object,goal,10}` | `6d0231af0e48`, `4c89574e1c53`, `c2d0f9fbbd82`, `95220f9a3421` |
| OpenVLA-OFT+ | `sii-research/openvla-7b-oft-finetuned-libero-plus` | `29b2a126f93d` |
| X-VLA (SimplerEnv) | `2toINF/X-VLA-WidowX`, `2toINF/X-VLA-Google-Robot` | `8d7ea1aaa948`, `afaad7ac52e4` |
| DB-CogACT (SimplerEnv) | `Dexmal/simpler-db-cogact` | `32885fa2b214` |

The π0 row is LeRobot's release, not the official OpenPI π0 weights. The converted OpenPI weights in its parent repository, `lerobot/pi0_libero_base`, were replaced by a LeRobot training run on 2025-09-12 (commit `63d287bd`), and users report that LeRobot's fine-tuned π0 makes little use of the camera images ([huggingface/lerobot#3591](https://github.com/huggingface/lerobot/issues/3591)). Our π0 results describe this checkpoint.

Each model runs with the configuration it is distributed with, except for the executed horizon where a study sets it. X-VLA runs with `--env.control_mode=absolute`, and both SmolVLA models use the camera-key map in `experiments/liberoplus/eval/rename_maps.json`. In the LeRobot 0.5.2 environment, π0 and π0.5 load the PaliGemma tokenizer from `Shangy/extracted_paligemma_pi05`; the fetch script sets this in their preprocessor configuration. In the LeRobot 0.6.0 environment they load `google/paligemma-3b-pt-224`, which requires `huggingface-cli login` with access to that repository.
