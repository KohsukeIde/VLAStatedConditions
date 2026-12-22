"""Print the registered camera rename map for a backbone, or nothing when it has none.

Kept as a file rather than inlined in the job template: the map is JSON, and quoting it through a
shell heredoc silently corrupted it once already.
"""
import json
import os
import sys

backbone = sys.argv[1] if len(sys.argv) > 1 else ""
registry_path = os.environ.get(
    "LIBERO_PLUS_RENAME_MAPS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "rename_maps.json"))
registry = json.load(open(registry_path))
mapping = registry.get(backbone)
if mapping:
    sys.stdout.write(json.dumps(mapping))
