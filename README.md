<div align="center">

# Success Rates Are Not Model Properties: Controlled Diagnostics for VLA Evaluation

[![arXiv](https://img.shields.io/badge/arXiv-2611.38676-b31b1b)](https://arxiv.org/abs/2611.38676)
[![Project Page](https://img.shields.io/badge/Project-Page-1f77b4)](https://kohsukeide.github.io/projects/vla-stated-conditions/)
[![License](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

Kohsuke Ide<sup>1,2</sup> · Hiroki Nishizawa<sup>1,3</sup> · Ryousuke Yamada<sup>1,4</sup> · Yue Qiu<sup>1</sup><br>
Yoshihiro Fukuhara<sup>1,5</sup> · Hirokatsu Kataoka<sup>1,6</sup> · Yutaka Satoh<sup>1,2</sup>

<sup>1</sup>National Institute of Advanced Industrial Science and Technology (AIST)<br>
<sup>2</sup>University of Tsukuba &nbsp; <sup>3</sup>Waseda University<br>
<sup>4</sup>Fundamental AI Lab, University of Technology Nuremberg &nbsp; <sup>5</sup>CADDi<br>
<sup>6</sup>Visual Geometry Group (VGG), University of Oxford

<img src="assets/teaser.png" alt="Controlled VLA diagnostics for initial states, delivered instructions and execution horizons" width="100%">

</div>

## Overview

A success rate is measured under conditions fixed by the benchmark or by the configuration distributed with the model.
We examine three conditions with the model fixed: which initial states are tested, what instruction the model receives, and how many predicted actions it executes between observations (the execution horizon).
We evaluate multiple VLA models on LIBERO and LIBERO-Plus, and repeat the execution study in SimplerEnv.
This repository provides evaluation and analysis code, adaptation training code, and recorded outcomes for rebuilding the paper's tables and reporting each model's response to these conditions.

## Reproducibility Levels

### Level 0: Rebuild the paper's tables from records

The [reproduction package](reproduce/README.md) runs on CPU without checkpoints or simulators.
Use CPython 3.9.6 and the pinned requirements:

```bash
python3.9 -m venv /tmp/paper-env
/tmp/paper-env/bin/python -m pip install -r reproduce/requirements.txt
PYTHON=/tmp/paper-env/bin/python bash reproduce/build_all.sh /tmp/paper-assets
PYTHON=/tmp/paper-env/bin/python bash reproduce/check.sh /tmp/paper-assets
```

Use a new or empty output directory. The check requires all 79 tables and macro files to match byte for byte, verifies that both required figures were regenerated, and checks summaries against episode records.

### Level 1: CPU tests

Use Python 3.10 or later with NumPy and pytest:

```bash
for d in tests/*/; do python -m pytest "$d"; done
```

Tests that need a LIBERO checkout skip unless `LIBERO_VANILLA_ROOT` is set; state integration tests also skip when local run outputs or cached state maps are absent. These tests validate the code and synthetic cases; they do not run GPU evaluations.

### Level 2: GPU evaluation per study

Prepare the environments and checkpoints in [setup/](setup/README.md), then follow the `experiments/<study>/README.md` linked below.
The [analysis setup](experiments/README.md#analysis-setup) separates the CPU table interpreter from GPU environments and documents the working directories.

## Repository Map

- `assets/`: the paper's teaser figure.
- `experiments/`: evaluation, adaptation training and analysis code organized by study.
- `reproduce/`: recorded inputs, table and figure builders, expected outputs and checks.
- `setup/`: pinned environments, upstream patches and checkpoint download scripts.
- `tests/`: CPU unit and synthetic tests.

## Experiments

| Experiment | Paper | Instructions |
|---|---|---|
| Initial-state coverage | Section 4.1, Appendix B | [`experiments/states`](experiments/states/README.md) |
| Adaptation case study and normalization controls | Section 4.1, Appendix B | [`experiments/adaptation`](experiments/adaptation/README.md) |
| LIBERO-Plus instruction repair and controls | Section 4.2, Appendix C | [`experiments/liberoplus`](experiments/liberoplus/README.md) |
| Neutral-word suffix and standard-LIBERO execution horizon | Sections 4.2 and 4.3 | [`experiments/standard_libero`](experiments/standard_libero/README.md) |
| LIBERO-Goal instruction swap | Section 4.2, Appendix C | [`experiments/goal_instruction`](experiments/goal_instruction/README.md) |
| Published-value parity | Appendix D | [`experiments/published_parity`](experiments/published_parity/README.md) |
| SimplerEnv execution horizon | Section 4.3, Appendix D | [`experiments/simplerenv_horizon`](experiments/simplerenv_horizon/README.md) |
| Real-robot orderings in SimplerEnv | Appendix D | [`experiments/simplerenv_real_robot`](experiments/simplerenv_real_robot/README.md) |


Appendix letters follow the paper's source order: A, Experimental Details; B, Initial States; C, Instruction; D, Executed Actions; E, Model Comparisons; F, A Toy Non-identifiability Construction.

## Notes on Recorded Results

`reproduce/records/data/pinned/` contains compressed per-episode outcomes and the saved aggregate inputs used by the builders.
Other files in `reproduce/records/data/` and `reproduce/records/source_snapshots/` contain saved summaries and analyses; `reproduce/records/reference_selection.json` records reference selection.
The CPU build validates input hashes and rebuilds dependent reports in a separate output directory. Saved summaries are not per-episode records: published-value parity and real-robot orderings are rebuilt from summaries, while the episode-backed analyses can be checked against individual outcomes.
The records do not include model checkpoints or training datasets; obtain those separately through [setup/](setup/README.md).

## Citation

```bibtex
@article{ide2026successrates,
  title = {Success Rates Are Not Model Properties: Controlled Diagnostics for VLA Evaluation},
  author = {Ide, Kohsuke and Nishizawa, Hiroki and Yamada, Ryousuke and Qiu, Yue and Fukuhara, Yoshihiro and Kataoka, Hirokatsu and Satoh, Yutaka},
  journal = {arXiv preprint arXiv:2611.38676},
  year = {2026}
}
```

## Acknowledgements

This code builds on or patches LeRobot, LIBERO, LIBERO-Plus, SimplerEnv, openvla-oft, hf-libero, robosuite, MuJoCo, bddl, ImageMagick, Wand and Gym.
It uses the model checkpoints and tokenizer/backbone assets listed in [setup/](setup/README.md), including π0, π0.5, SmolVLA, X-VLA, VLA-JEPA, MolmoAct2, EVO-1, OpenVLA-OFT, DB-CogACT, PaliGemma and SmolVLM2, and the Hugging Face Hub and LIBERO assets and demonstrations.
See the study environment files for the SimplerEnv dependencies and pinned versions.

## License

The code is released under the MIT license ([LICENSE](LICENSE)). `experiments/liberoplus/eval/language_instructions.txt` lists the instructions of [LIBERO-Plus](https://huggingface.co/datasets/Sylvest/LIBERO-plus) (MIT licence), and the patches in `setup/liberoplus_env/patches/` apply to LIBERO-Plus and robosuite.
