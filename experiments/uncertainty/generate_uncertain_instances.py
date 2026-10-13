"""
Generate the arrival-uncertainty test instances.

Base instances: the test instances with C = 1 (100 per vessels x berths
combination, 900 in total); their arrival times are the announced ETAs. For
every distribution in {normal, uniform, skewed} and beta in {1, 3, 10},
base instance i (sorted by file name) is realized with seed BASE_SEED + i
(uncertainty.realize_instance). The seed does not depend on beta, so the
deviations of the three levels are proportional (common random numbers).

Output: data/instances/uncertainty/<distribution>/beta<beta>/<base name>.txt in the usual
format (column 2 = actual arrival, column 3 = ETA, last column = original
vessel id; see uncertainty.realized_instance_text), plus manifest.csv.

Run from the repo root:
    python experiments/uncertainty/generate_uncertain_instances.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from BAPInstance import BAPInstance
from uncertainty import DISTRIBUTIONS, realize_instance, realized_instance_text

BASE_SEED = 5_000_000
BETAS = (1.0, 3.0, 10.0)
BASE_DIR = Path("data/instances/test")
OUT_DIR = Path("data/instances/uncertainty")


def base_files():
    return sorted(p for p in BASE_DIR.glob("*.txt") if re.search(r"_C1_r\d+\.txt$", p.name))


def main():
    files = base_files()
    print(f"{len(files)} base instances with C = 1")
    rows = []
    for idx, path in enumerate(files):
        base = BAPInstance.from_file(str(path))
        eta = np.asarray(base.arrival_times, dtype=float)
        for dist in DISTRIBUTIONS:
            for beta in BETAS:
                seed = BASE_SEED + idx
                realized = realize_instance(base, dist, beta, np.random.default_rng(seed))
                out = OUT_DIR / dist / f"beta{beta:g}" / path.name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(realized_instance_text(realized))
                dev = np.asarray(realized.arrival_times) - np.asarray(realized.eta)
                rows.append({"instance": path.name, "index": idx, "seed": seed,
                             "num_vessels": base.num_vessels, "num_berths": base.num_berths,
                             "distribution": dist, "beta": beta,
                             "mean_deviation": dev.mean(), "std_deviation": dev.std(),
                             "early_fraction": (dev < 0).mean(),
                             "reordered_fraction": np.mean(np.asarray(realized.original_order)
                                                           != np.arange(base.num_vessels)),
                             # positions each vessel moves in the arrival order
                             "mean_rank_shift": np.mean(np.abs(np.asarray(realized.original_order)
                                                               - np.arange(base.num_vessels))),
                             "file": str(out)})
    manifest = pd.DataFrame(rows)
    manifest.to_csv(OUT_DIR / "manifest.csv", index=False)
    print(manifest.groupby(["distribution", "beta"])[
        ["mean_deviation", "std_deviation", "early_fraction", "reordered_fraction", "mean_rank_shift"]].mean().round(3).to_string())
    print(f"Wrote {len(rows)} instances to {OUT_DIR}")


if __name__ == "__main__":
    main()
