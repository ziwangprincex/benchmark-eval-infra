#!/usr/bin/env python3
import json
from pathlib import Path
import sys
import time

root = Path(__file__).resolve().parent
argv = sys.argv[1:]
mode = (root / "mode").read_text() if (root / "mode").exists() else "normal"
if argv[0] == "run":
    name = argv[argv.index("--name") + 1]
    labels = dict(argv[i + 1].split("=", 1) for i, arg in enumerate(argv) if arg == "--label")
    if mode == "labels-mismatch":
        labels["benchmark-eval-infra.execution"] = "another-execution"
    container = {"Id": "immutable-" + name, "Config": {"Labels": labels}, "State": {"OOMKilled": False}}
    (root / (name + ".json")).write_text(json.dumps(container))
    (root / "started").write_text(name)
    if (root / "slow-run").exists():
        time.sleep(60)
    out = next(arg[len("type=bind,src="):-len(",dst=/output")] for arg in argv if arg.startswith("type=bind,src=") and arg.endswith(",dst=/output"))
    (Path(out) / "result.json").write_text('{"outcome":"completed","text":"ok","artifacts":[]}')
    sys.exit(0)
if argv[0] == "inspect":
    (root / "inspect-started").touch()
    if mode == "inspect-hangs":
        time.sleep(60)
    if mode == "inspect-fails":
        sys.stderr.write("Cannot connect to the Docker daemon\n")
        sys.exit(1)
    path = root / (argv[-1] + ".json")
    if not path.exists():
        sys.stderr.write("Error: No such container\n")
        sys.exit(1)
    print(json.dumps([json.loads(path.read_text())]))
    sys.exit(0)
if argv[0] == "rm":
    (root / "rm-args").write_text(json.dumps(argv))
    if mode == "rm-hangs":
        time.sleep(60)
    if mode == "rm-fails":
        sys.stderr.write("Container removal failed\n")
        sys.exit(1)
    path = root / (argv[-1].removeprefix("immutable-") + ".json")
    if path.exists() and json.loads(path.read_text())["Id"] == argv[-1]:
        path.unlink()
        sys.exit(0)
    sys.stderr.write("Error: No such container\n")
sys.exit(1)
