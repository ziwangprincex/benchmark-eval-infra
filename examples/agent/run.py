"""Offline command-protocol example. Replace the body with your existing runner."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
task = json.loads(Path(args.task).read_text())
assert "gold" not in task, "Reference answers must not enter the candidate process"
_, a, b = task["prompt"].split()
answer = str(int(a) + int(b))
output = Path(args.output)
(output / "answer.txt").write_text(answer)
(output / "result.json").write_text(json.dumps({
    "outcome": "completed", "text": answer, "artifacts": ["answer.txt"],
    "metadata": {"offline_demo": True},
}))
