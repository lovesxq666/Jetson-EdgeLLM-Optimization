#!/usr/bin/env python3
"""Summarize archived results; optionally summarize a new benchmark_ab output directory."""
import csv
import re
import sys
import statistics
from pathlib import Path
from collections import defaultdict
root = Path(__file__).resolve().parents[1]
groups = defaultdict(dict)
if len(sys.argv) > 1:
    for p in Path(sys.argv[1]).glob("*/*.csv"):
        match = re.fullmatch(r"(.+)_(baseline|optimized)_r(\d+)", p.parent.name)
        if not match or not p.name.startswith("e2e_"): continue
        task, group, repeat = match.groups()
        records = list(csv.DictReader(p.open()))
        if len(records) != 1: raise ValueError(f"Unexpected rows: {p}")
        row = records[0]
        ms = float(row["e2e_time_ms"])
        groups[(task, group)][int(repeat)] = (ms, float(row["throughput_tps"]))
else:
    for row in csv.DictReader((root / "benchmarks/summary/e2e_runs.csv").open()):
        groups[(row["task"], row["group"])][int(row["repeat"])] = (float(row["latency_ms"]),float(row["tokens_per_s"]))
print("task,baseline_ms,optimized_ms,baseline_tps,optimized_tps,reduction_pct,wins")
for task in sorted({k[0] for k in groups}):
    a,b = groups[(task,"baseline")],groups[(task,"optimized")]
    if not a or set(a)!=set(b): raise ValueError(f"Missing matched runs: {task}")
    am,bm = statistics.mean(x[0] for x in a.values()),statistics.mean(x[0] for x in b.values())
    at,bt = statistics.mean(x[1] for x in a.values()),statistics.mean(x[1] for x in b.values())
    print(f"{task},{am:.4f},{bm:.4f},{at:.4f},{bt:.4f},{100*(am-bm)/am:.3f},{sum(a[i][0]>b[i][0] for i in a)}/{len(a)}")
