"""
Heuristic reference values (FCFS, SPT, Priority, WTSP) on the larger validation
set, in the same '[(waiting, handling), normalized]' cell format that
evaluate_all.py writes.

Run from the repo root:
    python experiments/validation/compute_heuristics.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402
from evaluate_all import _eval_one  # noqa: E402

INSTANCE_DIR = os.path.join(ROOT, "data", "instances", "validation")
OUTPUT_CSV = os.path.join(ROOT, "results", "validation", "heuristics.csv")
HEURISTICS = ["FCFS", "SPT", "Priority", "WTSP"]

paths = sorted(os.path.join(INSTANCE_DIR, f) for f in os.listdir(INSTANCE_DIR) if f.endswith(".txt"))
database = {os.path.basename(p): {} for p in paths}
for name in HEURISTICS:
    for p in paths:
        inst, result = _eval_one((p, name, None, INSTANCE_DIR, False, "wtsp"))
        database[inst][name] = result
pd.DataFrame.from_dict(database, orient="index")[HEURISTICS].to_csv(OUTPUT_CSV)
print(f"Saved {OUTPUT_CSV} ({len(paths)} instances)")
