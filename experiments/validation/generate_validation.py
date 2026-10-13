"""
Validation set of the paper (used to select the configuration of the agent):
(10 vessels, 3 berths) and (30 vessels, 5 berths), C in {0.5, 1, 2}, with
17 instances per combination (102 instances).

Seeds 200000001..200000102, disjoint from training (10001..12004) and test
(43..2742).

Run from the repo root:
    python experiments/validation/generate_validation.py
"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from generator import generate_instance_exponential  # noqa: E402

OUTPUT_DIR = os.path.join(ROOT, "data", "instances", "validation")
CONFIGS = [(10, 3), (30, 5)]
C_LIST = [0.5, 1, 2]
Q = 17
SEED_BASE = 200000000

os.makedirs(OUTPUT_DIR, exist_ok=True)
count = 0
for q in range(Q):
    for num_vessels, num_berths in CONFIGS:
        for C_val in C_LIST:
            count += 1
            text = generate_instance_exponential(
                num_vessels=num_vessels, num_berths=num_berths,
                seed=SEED_BASE + count, C=C_val,
            )
            name = (f"instance_{count}_{num_vessels}v{num_berths}b"
                    f"_C{str(C_val).replace('.', '')}_r{q + 1}.txt")
            with open(os.path.join(OUTPUT_DIR, name), "w") as f:
                f.write(text)
print(f"Generated {count} instances in {OUTPUT_DIR}")
