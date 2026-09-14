#!/usr/bin/env python3
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
argv = sys.argv[1:]
if argv[0] == "run":
    name = argv[argv.index("--name") + 1]
    labels = dict(argv[i + 1].split("=", 1) for i, arg in enumerate(argv) if arg == "--label")
    container = {"Id": "immutable-" + name, "Config": {"Labels": labels}, "State": {"OOMKilled": True}}
    (root / (name + ".json")).write_text(json.dumps(container))
    sys.exit(137)
if argv[0] == "inspect":
    print(json.dumps([json.loads((root / (argv[-1] + ".json")).read_text())]))
    sys.exit(0)
if argv[0] == "rm":
    for path in root.glob("evalinfra-*.json"):
        if json.loads(path.read_text())["Id"] == argv[-1]:
            path.unlink()
            sys.exit(0)
sys.exit(1)
