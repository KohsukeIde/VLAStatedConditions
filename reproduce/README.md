# Rebuilding the paper's tables

```bash
python3.9 -m venv /tmp/paper-env
/tmp/paper-env/bin/python -m pip install -r reproduce/requirements.txt
PYTHON=/tmp/paper-env/bin/python bash reproduce/build_all.sh /tmp/paper-assets
PYTHON=/tmp/paper-env/bin/python bash reproduce/check.sh /tmp/paper-assets
```

Use CPython 3.9.6 with the pinned dependencies in `requirements.txt` and a new or empty output directory. `build_all.sh` copies the records into the output directory, checks their hashes and runs every builder. `check.sh` confirms that each of the 79 tables and macro files matches the paper byte for byte, that both figures are regenerated, and that the summary files agree with their episodes.

| Folder | Contents |
|---|---|
| `scripts/` | The builders and the build and check drivers |
| `records/` | The inputs, with episode records in `data/pinned/` |
| `expected/` | The paper's generated tables, macro files and figures |
| `config/` | The list of builders, their arguments, the inputs with their hashes, and the expected assets |

`records/source_snapshots/` holds saved analyses, and `records/reference_selection.json` the reference selection. The additional analyses read these records:

| Appendix analysis | Builder | Records under `records/data/pinned/` |
|---|---|---|
| Reference margins | `build_reference_margins.py` | `{C2,C3,BREADTH_h10}_pinned_episodes.jsonl.gz` |
| Held-out placements | `build_states_extra.py`, `build_app_states_extra.py` | `RB_{refseed,heldout_ref,heldout_h10,heldout_adapt}.jsonl.gz` |
| Human-demonstration fine-tuning | `build_adaptation_extra.py`, `build_app_states_extra.py` | `RB_{human_pi05,human_smolvla}.jsonl.gz` |
| Scripted SmolVLA fine-tuning | `build_adaptation_extra.py`, `build_app_states_extra.py` | `RB_{smolvla_scripted,base_pi05_h5,base_smolvla_h5,base_h10_std}.jsonl.gz` |
| Random words | `rebuild_instruction_reports.py`, `build_app_instruction_extra.py` | `RB_random_words_episodes.jsonl.gz` |
| Seeded instruction replication | `rebuild_instruction_reports.py`, `build_app_instruction_extra.py` | `RB_pairedrng_episodes.jsonl.gz` |
