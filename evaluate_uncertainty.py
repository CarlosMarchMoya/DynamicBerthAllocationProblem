"""
Evaluate the agent under arrival-time uncertainty (uncertainty.py).

Instances: the realized test instances written by
experiments/uncertainty/generate_uncertain_instances.py (the 900 test instances
with C = 1, one arrival realization per distribution and beta; actual arrivals
in column 2, ETAs in column 3).

Methods, all evaluated on the same realization:
  Static          agent trained without uncertainty (sees ETAs only)
  Uncertain       agent trained with the same distribution and beta
  Static-perfect  static agent with perfect information (knows actual arrivals)
  FCFS, SPT, Priority, WTSP   dispatching rules (act on arrived vessels only)

Writes a long CSV (instance, distribution, beta, method, objective, ...).
With --base-dir it also evaluates the original instances (reference without
uncertainty). The uncertainty-trained agents are obtained with
    python train_agent.py ... --arrival-noise <normal|uniform|skewed> --noise-beta <1|3|10>
(see README.md); if their weights are not found, only the other methods are run.

Run from the repo root:
    python evaluate_uncertainty.py --workers 8 --base-dir data/instances/test
"""
import argparse
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import torch

from BAPInstance import BAPInstance
from BAPEnvironment import BAPEnvironment
from agent import Agent, SingleGNNAgent
from evaluate_all import FCFSAgent, SPTAgent, PriorityAgent, WTSPAgent
from uncertainty import DISTRIBUTIONS, UncertainBAPEnvironment, load_realized_instance

BETAS = (1.0, 3.0, 10.0)
STATIC_WEIGHTS = "checkpoints/best_model.pth"
UNCERTAIN_WEIGHTS = "checkpoints/uncertainty/{dist}/beta{beta:g}/best_model_val.pth"
HIDDEN_DIM = 64
NORMALIZATION = "lower_bound"

_MODELS = {}


def load_model(path):
    model = SingleGNNAgent(vessel_features_dim=4, berth_features_dim=3, edge_features_dim=6,
                           hidden_dim=HIDDEN_DIM, num_layers=3)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["agent_state_dict"])
    model.eval()
    return model


def _init(static_weights, uncertain_weights):
    """uncertain_weights: path pattern with {dist} and {beta}, or None to skip them."""
    torch.set_num_threads(1)
    _MODELS["static"] = load_model(static_weights)
    for dist in DISTRIBUTIONS:
        for beta in BETAS:
            if uncertain_weights is None:
                continue
            path = uncertain_weights.format(dist=dist, beta=beta)
            if Path(path).exists():
                _MODELS[(dist, beta)] = load_model(path)


def run_agent(env, instance, model):
    env.reset(instance)
    agent = Agent(env, use_gnn=True)
    agent.model = model
    with torch.no_grad():
        agent.solve(verbose=0, deterministic=True)
    return float(sum(env.objective_function))


def run_rule(env, instance, cls):
    env.reset(instance)
    cls(env).solve()
    return float(sum(env.objective_function))


def evaluate_instance(task):
    instances_dir, name = task
    rows = []
    for dist in DISTRIBUTIONS:
        for beta in BETAS:
            path = Path(instances_dir) / dist / f"beta{beta:g}" / name
            realized = load_realized_instance(path)
            env = UncertainBAPEnvironment(normalization=NORMALIZATION, distribution=dist, beta=beta)
            results = {"Static": run_agent(env, realized, _MODELS["static"])}
            if (dist, beta) in _MODELS:
                results["Uncertain"] = run_agent(env, realized, _MODELS[(dist, beta)])
            for method, cls in (("FCFS", FCFSAgent), ("SPT", SPTAgent),
                                ("Priority", PriorityAgent), ("WTSP", WTSPAgent)):
                results[method] = run_rule(env, realized, cls)
            # perfect information: the same realization read as a static instance
            results["Static-perfect"] = run_agent(BAPEnvironment(normalization=NORMALIZATION),
                                                  BAPInstance.from_file(str(path)), _MODELS["static"])
            for method, objective in results.items():
                rows.append({"instance": name, "num_vessels": realized.num_vessels,
                             "num_berths": realized.num_berths, "distribution": dist, "beta": beta,
                             "method": method, "objective": objective})
    return rows


def evaluate_base_instance(path):
    """Reference without uncertainty: the original instance (actual arrivals = ETAs)."""
    inst = BAPInstance.from_file(str(path))
    env = BAPEnvironment(normalization=NORMALIZATION)
    results = {"Static": run_agent(env, inst, _MODELS["static"])}
    for method, cls in (("FCFS", FCFSAgent), ("SPT", SPTAgent),
                        ("Priority", PriorityAgent), ("WTSP", WTSPAgent)):
        results[method] = run_rule(env, inst, cls)
    return [{"instance": path.name, "num_vessels": inst.num_vessels, "num_berths": inst.num_berths,
             "distribution": "none", "beta": 0.0, "method": m, "objective": o}
            for m, o in results.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--instances-dir", default="data/instances/uncertainty")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--static-only", action="store_true",
                        help="Skip the uncertainty-trained agents (e.g. before they are trained)")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N instances")
    parser.add_argument("--output-csv", default="results/uncertainty/results_uncertainty.csv")
    parser.add_argument("--static-weights", default=STATIC_WEIGHTS)
    parser.add_argument("--uncertain-weights", default=UNCERTAIN_WEIGHTS,
                        help="Path pattern of the uncertainty-trained agents, with {dist} and {beta}")
    parser.add_argument("--base-dir", default=None,
                        help="Also evaluate the original instances with C = 1 of this directory "
                             "(reference without uncertainty)")
    parser.add_argument("--base-output-csv", default="results/uncertainty/results_no_uncertainty.csv")
    args = parser.parse_args()
    initargs = (args.static_weights, None if args.static_only else args.uncertain_weights)

    if args.base_dir:
        base = sorted(p for p in Path(args.base_dir).glob("*.txt") if re.search(r"_C1_r\d+\.txt$", p.name))
        base = base[:args.limit] if args.limit else base
        with Pool(args.workers, initializer=_init, initargs=initargs) as pool:
            rows = [r for rs in pool.map(evaluate_base_instance, base) for r in rs]
        Path(args.base_output_csv).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.base_output_csv, index=False)
        print(f"{len(base)} base instances -> {args.base_output_csv}", flush=True)

    names = sorted(p.name for p in (Path(args.instances_dir) / DISTRIBUTIONS[0] / f"beta{BETAS[0]:g}").glob("*.txt"))
    names = names[:args.limit] if args.limit else names
    print(f"{len(names)} instances", flush=True)
    tasks = [(args.instances_dir, n) for n in names]
    rows = []
    with Pool(args.workers, initializer=_init, initargs=initargs) as pool:
        for k, r in enumerate(pool.imap_unordered(evaluate_instance, tasks), 1):
            rows.extend(r)
            if k % 50 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} instances", flush=True)
    df = pd.DataFrame(rows)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    keys = ["instance", "distribution", "beta"]
    wtsp = df[df.method == "WTSP"][keys + ["objective"]].rename(columns={"objective": "wtsp"})
    df = df.merge(wtsp, on=keys)
    df["gap_wtsp"] = (df["objective"] / df["wtsp"] - 1) * 100
    print(df.groupby(["distribution", "beta", "method"])["gap_wtsp"].mean().unstack().round(2).to_string())
    print(f"Saved {args.output_csv}")


if __name__ == "__main__":
    main()
