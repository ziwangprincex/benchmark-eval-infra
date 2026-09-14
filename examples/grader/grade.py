"""Offline grader example: score the saved artifact without rerunning generation."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
task = json.loads(Path(args.task).read_text())
generation = task["generation"]
answer_path = Path(generation.get("artifact_dir") or ".") / "answer.txt"
correct = generation.get("outcome") != "model_failure" and answer_path.is_file() and answer_path.read_text().strip() == str(task["gold"]["answer"])
(Path(args.output) / "result.json").write_text(json.dumps({"score": float(correct), "reason": "Compare answer.txt with reference answer"}))
