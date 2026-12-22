#!/usr/bin/env python3
"""List literal generated targets of input, pendinginput and includegraphics.

Pass the paper root. Comments and TeX macro definitions with parameter targets are
ignored. Source section inputs are not generated assets. IfFileExists number inputs
are included through their input commands. Custom pendinggraphics calls are outside
this command inventory, as in the original release's two-figure scope.
"""
import argparse
import json
from pathlib import Path
import re


def inventory(root):
    sources = [root / 'main.tex', *sorted(root.glob('sections/*.tex')),
               *sorted(root.glob('appendix/*.tex'))]
    main = (root / 'main.tex').read_text()
    for name in re.findall(r'\\IfFileExists\{(tables/[^}]*numbers[^}]*\.tex)\}', main):
        sources.append(root / name)
    targets = set()
    for source in sources:
        text = re.sub(r'(?<!\\)%[^\n]*', '', source.read_text())
        for name in re.findall(r'\\(?:input|pendinginput|includegraphics)(?:\[[^\]]*\])?\{([^}]+)\}', text):
            if not name.startswith(('tables/', 'figures/')):
                continue
            if not Path(name).suffix:
                name += '.tex' if name.startswith('tables/') else '.pdf'
            if not (root / name).is_file():
                raise FileNotFoundError(name)
            targets.add(name)
    return sorted(targets)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paper', type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(args.paper), indent=2))
