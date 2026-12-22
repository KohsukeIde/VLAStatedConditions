#!/usr/bin/env python3
"""Record writes so that copied input tables cannot pass as regenerated outputs."""
import json
import os
from pathlib import Path
import runpy
import sys

out = Path(os.environ['REPRODUCE_OUT']).resolve()
package = Path(__file__).resolve().parents[1]
script = sys.argv[1]
written = set()
read = set()


def audit(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = Path(os.fsdecode(args[0])).absolute()
    try:
        relative = path.relative_to(out)
    except ValueError:
        return
    mode, flags = args[1:3]
    if relative.parts[0] in ('tables', 'figures', 'data', 'source_snapshots') or str(relative) == 'reference_selection.json':
        if not ((mode and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY | os.O_RDWR)):
            read.add(str(relative))
    if (mode and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY | os.O_RDWR):
        if relative.parts[0] in ('tables', 'figures', 'data', 'source_snapshots') or str(relative) == 'reference_selection.json':
            written.add(str(relative))


sys.addaudithook(audit)
sys.argv = [str(package / 'scripts' / script)]
sys.argv += [str(out / a) for a in json.loads((package / 'config' / 'builder_arguments.json').read_text()).get(script, [])]
if script == 'build_reference_selection.py':
    sys.argv += ['--output', str(out / 'reference_selection.json')]
try:
    runpy.run_path(sys.argv[0], run_name='__main__')
finally:
    (out / '.builder_outputs.json').write_text(json.dumps(sorted(written)) + '\n')
    (out / '.builder_reads.json').write_text(json.dumps(sorted(read)) + '\n')
