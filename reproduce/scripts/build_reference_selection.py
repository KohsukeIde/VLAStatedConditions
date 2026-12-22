#!/usr/bin/env python3
"""Reconstruct the reference mask from complete, paired episode outcomes."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

RECORDS = Path(__file__).resolve().parents[1] / 'records'


def build():
    source = RECORDS / 'data/pinned/C2_pinned_episodes.jsonl.gz'
    groups = defaultdict(dict)
    labels = set()
    with gzip.open(source, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            if row['part'] != 'state_default' or row['policy'] not in ('vjepa', 'vlajepa_official_ckpt'):
                continue
            labels.add(row['policy'])
            cell = (int(row['task']), float(row['dx']), float(row['dy']))
            if cell[1:] == (0.0, 0.0):
                continue
            key = (int(row['seed']), int(row['bank_state']))
            if key in groups[cell]:
                raise SystemExit('duplicate reference episode: %s %s' % (cell, key))
            if not row['pin_exact']:
                raise SystemExit('reference episode does not have an exact initial-state pin')
            groups[cell][key] = bool(row['success'])
    expected_keys = {(s, i) for s in range(3) for i in range(20)}
    candidates = []
    for (task, dx, dy), episodes in sorted(groups.items()):
        if set(episodes) != expected_keys:
            raise SystemExit('incomplete reference seeds/states for %s' % ((task, dx, dy),))
        successes = sum(episodes.values())
        candidates.append(dict(task=task, dx=dx, dy=dy, successes=successes, trials=60,
                               success_rate=successes / 60, kept=4 * successes >= 3 * 60,
                               successes_by_seed={str(s): sum(episodes[s, i] for i in range(20)) for s in range(3)}))
    if len(candidates) != 50 or any(sum(c['task'] == t for c in candidates) != 5 for t in range(10)):
        raise SystemExit('expected five translated candidates for each of ten tasks')
    kept = sum(c['kept'] for c in candidates)
    if kept != 27:
        raise SystemExit('reference mask disagrees with paper: expected 27 kept, got %d' % kept)
    mask_path = RECORDS / 'source_snapshots/REFERENCE_MASKS.v1.json'
    mask = json.loads(mask_path.read_text())
    if mask['registered_seeds'] != [0, 1, 2] or mask['episodes_per_cell'] != 20:
        raise SystemExit('reference mask seeds or episode count disagree')
    by_cell = {(c['task'], c['dx'], c['dy']): c for c in candidates}
    checked = 0
    for task, entry in mask['tasks'].items():
        for cell in entry['cells'].values():
            if cell['role'] == 'bench':
                continue
            actual = by_cell[int(task), float(cell['dx']), float(cell['dy'])]
            if (actual['kept'] != cell['in_mask'] or actual['successes'] != cell['successes']
                    or actual['trials'] != cell['trials'] or cell['threshold'] != 0.75):
                raise SystemExit('reference mask disagrees at task %s, cell %s' % (task, cell['cell_id']))
            checked += 1
    selection_path = RECORDS / 'data/selection.json'
    selection = json.loads(selection_path.read_text())
    # The source file describes a different analysis, not a candidate mask.
    if not {'n_strata', 'n_pairs', 'rules'} <= selection.keys():
        raise SystemExit('selection.json schema changed; inspect its reference-selection meaning before proceeding')
    note = 'selection.json describes adaptation checkpoint selection and contains no condition mask; not a 50-cell cross-check'
    print('Reference selection: 27/50 kept; %d historical mask cells agree. NOTE: %s' % (checked, note))
    return dict(reference_model='VLA-JEPA', checkpoint='vlajepa_official_ckpt', raw_policy_labels=sorted(labels),
                hugging_face_id='lerobot/VLA-JEPA-LIBERO', checkpoint_revision=None,
                checkpoint_digest=mask['reference_policy']['checkpoint_sha256'], threshold=0.75,
                evaluation_seeds=[0, 1, 2], initial_states=list(range(20)),
                candidate_count=50, kept_count=kept, candidates=candidates,
                cross_checks=dict(historical_mask_cells=checked, historical_mask_tasks=sorted(mask['tasks']),
                                  selection_json=note),
                input_sha256={str(p.relative_to(RECORDS)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (source, mask_path, selection_path)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=RECORDS / 'reference_selection.json')
    args = parser.parse_args()
    result = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
