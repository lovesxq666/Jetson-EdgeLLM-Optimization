#!/usr/bin/env python3
"""Recompute exact output agreement on saved, sanitized inference responses."""
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1] / "benchmarks/raw/accuracy"
answers = json.loads((root/"inputs/answers.json").read_text())
for path in sorted((root/"baseline").glob("*/output.json")):
    task = path.parent.name
    base = json.loads(path.read_text())["responses"]
    opt = json.loads((root/"optimized"/task/"output.json").read_text())["responses"]
    assert len(base)==len(opt)
    print(task, sum(a["output_text"]==b["output_text"] for a,b in zip(base,opt)), "/",len(base))
    if task == "objective_logprobs10":
        print("Strict stripped objective answers:",sum(x["output_text"].strip()==a for x,a in zip(base,answers)),sum(x["output_text"].strip()==a for x,a in zip(opt,answers)), "/",len(answers))
