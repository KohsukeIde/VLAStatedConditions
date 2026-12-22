#!/usr/bin/env python3
"""Check required paper assets against actual builder writes and successful exits."""
import difflib
import json
from pathlib import Path
import sys


package = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1])
manifest_file = out / 'build_manifest.json'
manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
generated = set(manifest.get('generated', []))
expected_names = set(json.loads((package / 'config' / 'paper_assets.json').read_text()))
# Only explicitly enumerated provenance headers may differ.
headers = json.loads((package / 'config' / 'header_exceptions.json').read_text())
identical = equivalent = figures = failed = 0
actual_expected = {str(p.relative_to(package / 'expected'))
                   for p in (package / 'expected').rglob('*') if p.is_file()}
if actual_expected != expected_names:
    print('EXPECTED INVENTORY MISMATCH')
    failed += 1
for name in sorted(expected_names):
    expected, actual = package / 'expected' / name, out / name
    if not actual.is_file() or name not in generated or not actual.stat().st_size:
        print('NOT REGENERATED ' + name)
        failed += 1
        continue
    if name.startswith('figures/'):
        figures += 1
        continue
    a, b = expected.read_bytes(), actual.read_bytes()
    if a == b:
        identical += 1
    elif name in headers and a.splitlines(keepends=True)[1:] == b.splitlines(keepends=True)[1:] and b.splitlines()[0].decode() == headers[name]:
        equivalent += 1
    else:
        print('DIFFERENT ' + name)
        failed += 1
        print(''.join(difflib.unified_diff(a.decode().splitlines(True), b.decode().splitlines(True),
                                         fromfile='expected/' + name, tofile='actual/' + name)), end='')
builders = json.loads((package / 'config' / 'builders.json').read_text())
if [e['script'] for e in manifest.get('builders', [])] != ['build_reference_selection.py'] + builders or any(e['returncode'] for e in manifest.get('builders', [])):
    print('BUILD INCOMPLETE')
    failed += 1
print('%s: %d byte-identical tables, %d header-only differences, %d figures built, %d failures' %
      ('FAIL' if failed else 'PASS', identical, equivalent, figures, failed))
sys.exit(bool(failed))
