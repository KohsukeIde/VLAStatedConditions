#!/usr/bin/env python3
"""Validate the configuration record each pinned attempt writes (pinned_config.attempt-<id>.json).

The record carries the checkpoint path and the hash of its config.json, the effective and default
horizon, the control mode, the rename map, and the paths and hashes of the LeRobot sources and of
the task's BDDL and initial-state files. validate_metadata() checks every listed file against its
recorded hash, the default horizon against the checkpoint's config.json, the control mode against
the policy, and the task's instruction and asset names against the LIBERO task map under
LIBERO_VANILLA_ROOT. pinned_aggregate.py calls it for every cell.

  LIBERO_VANILLA_ROOT=... python3 pinned_config_check.py --root WORK_ROOT [pinned_config.attempt-*.json ...]

Without explicit paths, every pinned_config.attempt-*.json under WORK_ROOT/results is checked.
Prints one JSON object per record; the exit status is 0 only when all records pass.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from pinned_common import require

ASSETS = ('checkpoint_config', 'libero_py', 'lerobot_eval_py', 'bddl', 'init_states')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def file_record(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256(path)}


def vanilla_root(vanilla=None):
    value = vanilla or os.environ.get('LIBERO_VANILLA_ROOT')
    require(bool(value), 'set LIBERO_VANILLA_ROOT to the vanilla LIBERO checkout the cells ran on')
    return Path(value).resolve()


def validate_metadata(meta, root, vanilla=None):
    for key in ASSETS:
        asset = meta[key]
        require(re.fullmatch('[0-9a-f]{64}', asset['sha256']) is not None, 'invalid hash: ' + key)
        path = Path(asset['path'])
        require(path.is_absolute() and path.is_file(), 'missing configuration asset: ' + str(path))
        require(sha256(path) == asset['sha256'], 'configuration asset changed: ' + key)
    checkpoint = Path(meta['checkpoint_path'])
    require(checkpoint.resolve() == (Path(root) / 'ckpts' / meta['policy']).resolve(), 'checkpoint path mismatch')
    # file_record resolves symlinks (ckpts/<policy>/config.json may point into a download cache), so
    # compare resolved paths; the recorded path is resolved too, since the cache directory may have
    # been moved behind a symlink after the run. The content must still hash to the recorded value.
    current = (checkpoint / 'config.json').resolve()
    require(Path(meta['checkpoint_config']['path']).resolve() == current and
            sha256(current) == meta['checkpoint_config']['sha256'], 'checkpoint config mismatch')
    raw = json.loads((checkpoint / 'config.json').read_text())
    require(type(meta['default_horizon']) is int and meta['default_horizon'] > 0 and
            raw['n_action_steps'] == meta['default_horizon'], 'checkpoint default mismatch')
    require(type(meta['n_action_steps']) is int and meta['n_action_steps'] ==
            (meta['horizon'] if meta['horizon'] is not None else meta['default_horizon']), 'effective horizon mismatch')
    require(meta['control_mode'] == ('absolute' if meta['policy'] == 'xvla' else 'relative'), 'control mode mismatch')
    require(isinstance(meta['rename_map'], dict), 'invalid rename map')
    require(meta['chunk_size'] is None or type(meta['chunk_size']) is int and meta['chunk_size'] > 0,
            'invalid chunk size')
    vanilla = vanilla_root(vanilla)
    require(all(Path(meta[k]['path']).resolve().is_relative_to(vanilla) for k in ('bddl', 'init_states')),
            'non-vanilla benchmark assets')
    # LIBERO derives language from task filenames, not the capitalized BDDL language form.
    task_map_path = vanilla / 'libero/libero/benchmark/libero_suite_task_map.py'
    tree = ast.parse(task_map_path.read_text())
    maps = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and
            any(isinstance(t, ast.Name) and t.id == 'libero_task_map' for t in n.targets)]
    require(len(maps) == 1, 'invalid benchmark task map')
    name = maps[0][meta['suite']][meta['task']]
    text = name
    if text[0].isupper():
        text = text[text.find('SCENE') + (8 if 'SCENE10' in text else 7):]
    require(meta['original_instruction'] == text.replace('_', ' '), 'benchmark instruction mismatch')
    require(Path(meta['bddl']['path']).name == name + '.bddl' and
            Path(meta['init_states']['path']).name == name + '.pruned_init', 'benchmark task asset mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=Path('.'), help='the run directory (WORK_ROOT)')
    parser.add_argument('--vanilla-root', type=Path, help='the LIBERO checkout (default: LIBERO_VANILLA_ROOT)')
    parser.add_argument('configs', type=Path, nargs='*')
    args = parser.parse_args()
    paths = args.configs or sorted(args.root.glob('results/eval/libero/*/*/pin*/chunk_*/pinned_config.attempt-*.json'))
    output = []
    for path in paths:
        try:
            meta = json.loads(path.read_text())
            validate_metadata(meta, args.root, args.vanilla_root)
            output.append(dict(config=str(path), passed=True))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            output.append(dict(config=str(path), passed=False, error=str(exc)))
    print(json.dumps(output, indent=2))
    return 0 if output and all(r['passed'] for r in output) else 1


if __name__ == '__main__':
    sys.exit(main())
