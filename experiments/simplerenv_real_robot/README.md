# Real-robot orderings in SimplerEnv

Appendix D. Octo-base, three RT-1 checkpoints (begin, 15%, converged) and RT-1-X are evaluated on Google Robot pick-coke-can at the 25 standard placements and at eight translated placement cells. A scripted controller with access to the simulator state selects the cells it can solve. Each simulated ordering of the five checkpoints, by standard score and by reference-selected success, is compared with the published real-robot success rates of SimplerEnv (Li et al., 2024) by Kendall's tau-b and MMRV.

## Run

```bash
cd experiments/simplerenv_real_robot
ENV_PYTHON=... SIMPLERENV_DIR=... RT1_CHECKPOINT_ROOT=... LANGEMBED_MODEL_PATH=... \
TFHUB_CACHE_DIR=... HF_HOME=... OUTPUT_DIR="$WORK_ROOT/simplerenv_real_robot" GPU_ID=0 bash run_real_robot.sh
```

The launcher documents its variables at its top. It runs the three stages (`parity`, `reference`, `field`) and then the analysis. A stage can run on its own (`bash run_real_robot.sh parity`), and on several GPUs by giving each invocation a slice (`python run_episodes.py --stage field --start 0 --end 672`). Results accumulate in `OUTPUT_DIR/results.jsonl`, and `bash run_real_robot.sh analyze` computes the statistics from them.

## Files

| File | Role |
|---|---|
| `episodes.py`, `episode_manifest.json.gz` | The 3,876 episodes with their seeds and placements |
| `run_episodes.py` | Runs a stage or a slice of the episodes |
| `parse_results.py` | Tabulates success per checkpoint and cell |
| `select_conditions.py` | The reference-selection rule |
| `analyze.py` | Kendall's tau-b, MMRV and their intervals |
| `run_real_robot.sh` | Runs the three stages and the analysis |
| `reference/` | The scripted reference controller and the placement geometry |
| `checkpoint_hashes.json` | Checksums for `run_episodes.py --verify-checkpoints` |
| `environment/simplerenv_versions.env` | Pinned commits, versions and checkpoint revisions |

The 3,876 episodes are 2,100 parity episodes (three can orientations, four robot URDFs), 432 reference episodes and 1,344 field episodes. A cell is selected when the scripted controller succeeds on at least 5 of its 6 placements for every URDF at both simulator frequencies. The intervals come from a seeded bootstrap over placements and a Beta posterior over the real-robot counts.
