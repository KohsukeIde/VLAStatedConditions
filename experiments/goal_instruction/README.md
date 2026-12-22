# LIBERO-Goal instruction swap

Section 4.2 and Appendix C.

Commands run from the repository root unless they `cd` first; `REPO` is this checkout and `WORK_ROOT` the working directory (see [setup](../../setup/README.md)).

Same environment, checkpoints and variables as the [standard-LIBERO sweep](../standard_libero/README.md). Each of the 400 cells (8 models x 5 conditions x 10 tasks) runs a LIBERO-Goal task on its 50 initial states with one instruction condition: the task's own instruction (`orig`), the instruction of another task of the suite (`wrong`), the own instruction with 2 or 8 neutral words appended (`sfx2`, `sfx8`), or no instruction (`empty`). `eval_goal_instruction.py` records the ten goal predicates of the suite before and during every episode, so completion of the requested and of the original task are both known.

```bash
cd experiments/goal_instruction
python run_goal_instruction.py --dry-run     # 400 cells and their commands
python run_goal_instruction.py               # CONDITIONS, POLICY_FILTER, TASKS restrict a run
bash run_analysis.sh --out-dir "$WORK_ROOT/goal_analysis" --root "$WORK_ROOT" \
    --calibration "$WORK_ROOT/analysis/endpoint_rates.json"     # the calibration is optional
```

Cells whose `goal_episodes.final.json` exists are skipped. `run_analysis.sh` validates the cells (`aggregate_goal_instruction.py`), imports the aggregate into the per-episode record `goal_instruction.json` (`build_goal_instruction.py --import`) and writes `goal_instruction_analysis.json`, `goal_instruction.tex` and `goal_instruction_numbers.tex`: success rates with Wilson intervals, paired task-stratified bootstrap contrasts against `orig` (10,000 replicates, seed 20260924), the redirection statistics (completion of the named task under the swapped instruction) and each model's A/B category. These are the LIBERO-Goal table of Section 4.2 and Appendix C and the Goal macros. `--calibration` adds each model's standard-LIBERO Goal rate at its shipped horizon as `calibration_pct`; `--episodes FILE` analyses an existing record. Expected values: SmolVLA 77.6 with its own instruction, 16.0 with two neutral words; every model completes the original task in 0.0% of episodes under another task's instruction.
