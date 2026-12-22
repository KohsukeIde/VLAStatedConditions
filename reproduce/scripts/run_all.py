#!/usr/bin/env python3
"""Prepare an isolated build tree and execute the original asset order, failing fast."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


PACKAGE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out_dir', type=Path)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if out == PACKAGE or PACKAGE in out.parents:
        raise SystemExit('OUT_DIR must be outside the reproduction package')
    if out.exists() and any(out.iterdir()):
        raise SystemExit('OUT_DIR must be empty: stale products would invalidate verification')
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    inputs = json.loads((PACKAGE / 'config' / 'inputs.json').read_text())
    for name, entry in inputs.items():
        source = PACKAGE / 'records' / name
        if not source.is_file():
            raise SystemExit('missing required input: records/' + name)
        if hashlib.sha256(source.read_bytes()).hexdigest() != entry['sha256']:
            raise SystemExit('input hash differs: records/' + name)
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    for folder in ('tables', 'figures', 'data', 'source_snapshots', '.cache'):
        (out / folder).mkdir(exist_ok=True)
    env = dict(os.environ, REPRODUCE_OUT=str(out), GOAL_INSTRUCTION_ROOT=str(out), MPLCONFIGDIR=str(out / '.cache'),
               XDG_CACHE_HOME=str(out / '.cache'), PYTHONDONTWRITEBYTECODE='1',
               MPLBACKEND='Agg', CUDA_VISIBLE_DEVICES='')
    # Some imported modules locate siblings through ROOT/scripts.
    shutil.copytree(PACKAGE / 'scripts', out / 'scripts')
    manifest = dict(builders=[], generated=[], pending_input=[])
    manifest_path = out / 'build_manifest.json'
    generated = set()
    builders = json.loads((PACKAGE / 'config' / 'builders.json').read_text())
    for name in ['build_reference_selection.py'] + builders:
        print('Running ' + name, flush=True)
        command = [sys.executable, str(PACKAGE / 'scripts/run_builder.py'), name]
        result = subprocess.run(command, env=env)
        trace = out / '.builder_outputs.json'
        if trace.exists():
            generated.update(json.loads(trace.read_text()))
            trace.unlink()
        reads = out / '.builder_reads.json'
        manifest['builders'].append(dict(script=name, returncode=result.returncode,
                                         reads=json.loads(reads.read_text()) if reads.exists() else []))
        if reads.exists():
            reads.unlink()
        manifest['generated'] = sorted(generated)
        manifest['elapsed_seconds'] = round(time.monotonic() - start, 3)
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        if result.returncode:
            raise SystemExit('FAILED ' + name + '; stopped without running later builders')
    # Column headers over numeric columns are centred after every builder has written its table (as in the paper).
    tables = sorted(str(p) for p in (out / 'tables').glob('*.tex'))
    if tables:
        result = subprocess.run([sys.executable, str(PACKAGE / 'scripts' / 'center_table_headers.py')] + tables, env=env)
        if result.returncode:
            raise SystemExit('FAILED center_table_headers.py')
    print('Finished %d builders in %.1f CPU-wall seconds' % (len(manifest['builders']), time.monotonic() - start))


if __name__ == '__main__':
    main()
