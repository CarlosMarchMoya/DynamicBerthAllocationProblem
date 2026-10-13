#!/usr/bin/env python3
"""
Merge the Lv et al. DQN sweep results into one long/tidy CSV, combining:

  1. DQN_*.csv shards produced by eval_lv.py --agent-only (one per trained
     checkpoint: num_berths x normalization x hidden_dims x learning_rate x
     epsilon_decay x seed) -- each row is one (instance, DQN) evaluation.
  2. FCFS/SPT/Priority/WTSP baseline costs read directly from the main
     repository's results/test/heuristics_gurobi.csv --
     NOT recomputed. Those heuristics don't depend on any checkpoint (only
     on the instance itself, whose filename already encodes num_berths), so
     that shared CSV -- already computed once for the GNN comparison -- is
     reused as-is instead of re-running anything.

The shared CSV's cell format is '[(waiting_cost, handling_cost), normalized]'
where waiting_cost/handling_cost are priority-weighted sums (see
BAPEnvironment.step()'s objective_function tracking) -- their sum is exactly
the same priority*(waiting_time + handling_time) total used as `cost` in the
DQN shards, so the two are directly comparable without rescaling.

Usage:
    python merge_lv_sweep_shards.py \
        --shards-dir results_shards_lv_sweep \
        --wtsp-csv ../../results/test/heuristics_gurobi.csv \
        --output-csv results_shards_lv_sweep/combined_lv_results.csv
"""
from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

import pandas as pd

DQN_SHARD_RE = re.compile(
    r"^DQN_berths(?P<berths>\d+)_(?P<norm>[a-z_]+)_hidden(?P<hidden>[\d-]+)"
    r"_lr(?P<lr>[0-9.eE+-]+)_eps(?P<eps>[0-9.]+)_seed(?P<seed>\d+)\.csv$"
)
INSTANCE_RE = re.compile(r"_(\d+)v(\d+)b_(C\w+?)(?:_r\d+)?\.txt")

BASELINE_HEURISTICS = ["FCFS", "SPT", "Priority", "WTSP"]


def decode_congestion(tag: str) -> float:
    digits = tag[1:]
    if digits.startswith("0"):
        return float("0." + digits[1:]) if len(digits) > 1 else 0.0
    return float(digits)


def parse_instance_name(name: str):
    m = INSTANCE_RE.search(name)
    if not m:
        return None, None, None
    return int(m.group(1)), int(m.group(2)), decode_congestion(m.group(3))


def parse_cell(cell):
    """Same format as evaluate_all.py / scripts/merge_sweep_shards.py: '[(waiting, handling), normalized]'."""
    if pd.isna(cell):
        return float("nan"), float("nan"), True
    s = str(cell).strip()
    if s in ("-", ""):
        return float("nan"), float("nan"), True
    timeout = bool(re.search(r"\*", s))
    s = s.replace("*", "")
    try:
        (w, h), _normalized = ast.literal_eval(s)
        return float(w), float(h), timeout
    except Exception:
        return float("nan"), float("nan"), True


def load_dqn_shards(shards_dir: Path) -> pd.DataFrame:
    shard_files = sorted(shards_dir.glob("DQN_berths*.csv"))
    if not shard_files:
        raise FileNotFoundError(f"No DQN_berths*.csv shards found in {shards_dir}")

    frames = []
    skipped = []
    for f in shard_files:
        m = DQN_SHARD_RE.match(f.name)
        if not m:
            skipped.append(f.name)
            continue
        shard = pd.read_csv(f)
        shard["method"] = "DQN"
        shard["normalization"] = m.group("norm")
        shard["hidden_dims"] = m.group("hidden").replace("-", " ")
        shard["learning_rate"] = m.group("lr")
        shard["epsilon_decay"] = float(m.group("eps"))
        shard["seed"] = int(m.group("seed"))
        shard["timeout"] = False
        frames.append(shard)

    if skipped:
        print(f"[WARN] {len(skipped)} file(s) did not match the expected DQN shard filename pattern:")
        for name in skipped:
            print(f"        - {name}")

    print(f"Loaded {len(frames)} DQN shard(s) -> {sum(len(f) for f in frames)} rows")
    return pd.concat(frames, ignore_index=True)


def load_baseline_heuristics(wtsp_csv: Path) -> pd.DataFrame:
    raw = pd.read_csv(wtsp_csv, index_col=0)

    rows = []
    for instance, row in raw.iterrows():
        num_vessels, num_berths, congestion = parse_instance_name(instance)
        if num_vessels is None:
            continue
        for method in BASELINE_HEURISTICS:
            if method not in raw.columns:
                continue
            waiting, handling, timeout = parse_cell(row[method])
            cost = waiting + handling
            rows.append({
                "instance": instance, "num_vessels": num_vessels,
                "num_berths": num_berths, "congestion": congestion,
                "method": method, "waiting_cost": waiting, "handling_cost": handling,
                "cost": cost, "normalized": cost / num_vessels, "mean_wait": float("nan"),
                "normalization": float("nan"), "hidden_dims": float("nan"),
                "learning_rate": float("nan"), "epsilon_decay": float("nan"),
                "seed": float("nan"), "timeout": timeout,
            })

    df = pd.DataFrame(rows)
    print(f"Loaded baseline heuristics from {wtsp_csv} -> {len(df)} rows "
          f"({df['instance'].nunique()} instances x {len(BASELINE_HEURISTICS)} heuristics)")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-dir", type=Path, default=Path("results_shards_lv_sweep"))
    parser.add_argument(
        "--wtsp-csv", type=Path,
        default=Path("../../results/test/heuristics_gurobi.csv"),
        help="Shared CSV holding the FCFS/SPT/Priority/WTSP baseline columns (NOT recomputed)",
    )
    parser.add_argument(
        "--output-csv", type=Path,
        default=Path("results_shards_lv_sweep/combined_lv_results.csv"),
    )
    args = parser.parse_args()

    dqn_df = load_dqn_shards(args.shards_dir)
    baseline_df = load_baseline_heuristics(args.wtsp_csv)

    columns = [
        "instance", "num_vessels", "num_berths", "congestion", "method",
        "normalization", "hidden_dims", "learning_rate", "epsilon_decay", "seed",
        "waiting_cost", "handling_cost", "cost", "normalized", "mean_wait", "timeout",
    ]
    combined = pd.concat([dqn_df[columns], baseline_df[columns]], ignore_index=True)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output_csv, index=False)
    print(f"\nCombined -> {len(combined)} rows")
    print(f"Written to: {args.output_csv}")


if __name__ == "__main__":
    main()
