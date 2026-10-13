"""
Solve the DBAP benchmark instances of Kramer, Lalla-Ruiz, Iori & Voss with the
selected GNN agent and the dispatching-rule baselines.

Adaptations (see BAPInstance.from_dbap_file):
  - incompatible vessel-berth pairs (handling time 99999) have no edge in the
    state graph, so the agent can never select them; the dispatching rules only
    consider compatible pairs;
  - arrivals before the common berth opening time are moved to it; the removed
    waiting is a constant added back to the objective;
  - vessel weights are used as priorities (all 1 in these instances), so the
    objective is the total service time sum_v (c_v - a_v), the benchmark's one.

Every solution is checked for feasibility (each vessel served once, compatible
berth, no overlap, start >= arrival, completion <= deadline and berth closing),
and its objective is recomputed from the schedule with the original arrivals.

Run from the repo root:
    python experiments/benchmark/evaluate_dbap.py
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import torch

from BAPInstance import from_dbap_file
from BAPEnvironment import BAPEnvironment
from agent import Agent, SingleGNNAgent
from evaluate_all import FCFSAgent, SPTAgent, PriorityAgent, WTSPAgent

DEFAULT_WEIGHTS = "checkpoints/best_model.pth"


def original_arrivals(path):
    lines = [l for l in open(path).read().splitlines() if l.strip()]
    return list(map(int, lines[2].split()))


def check_solution(env, instance, arrivals_file):
    """Return (objective recomputed from the schedule, list of feasibility violations)."""
    vessels = env.scheduled_finished + env.scheduled_processing
    problems = []
    if len(vessels) != instance.num_vessels or len({v.id for v in vessels}) != instance.num_vessels:
        problems.append(f"{len(vessels)} scheduled vessels, expected {instance.num_vessels}")
    by_berth = {}
    objective = 0.0
    for v in vessels:
        a_orig = arrivals_file[instance.original_ids[v.id]]
        objective += v.priority * (v.end_time - a_orig)
        if not v.compatible[v.berth_assigned]:
            problems.append(f"vessel {v.id} at incompatible berth {v.berth_assigned}")
        if v.start_time < v.arrival_time:
            problems.append(f"vessel {v.id} starts before arrival")
        if v.end_time > instance.deadlines[v.id]:
            problems.append(f"vessel {v.id} ends at {v.end_time} > deadline {instance.deadlines[v.id]}")
        if v.end_time > instance.berth_closing[v.berth_assigned]:
            problems.append(f"vessel {v.id} ends after berth {v.berth_assigned} closes")
        by_berth.setdefault(v.berth_assigned, []).append((v.start_time, v.end_time))
    for b, spans in by_berth.items():
        spans.sort()
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            if s2 < e1:
                problems.append(f"overlap at berth {b}")
    return objective, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--instances-dir", default="data/benchmark")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--normalization", default="lower_bound")
    parser.add_argument("--output-csv", default="results/benchmark/results_dbap.csv")
    args = parser.parse_args()

    torch.set_num_threads(1)
    model = SingleGNNAgent(vessel_features_dim=4, berth_features_dim=3, edge_features_dim=6,
                           hidden_dim=args.hidden_dim, num_layers=3)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["agent_state_dict"])
    model.eval()

    methods = [("FCFS", FCFSAgent), ("SPT", SPTAgent), ("Priority", PriorityAgent),
               ("WTSP", WTSPAgent), ("GNN", None)]
    rows = []
    for path in sorted(Path(args.instances_dir).glob("*.txt")):
        instance = from_dbap_file(str(path))
        arrivals_file = original_arrivals(path)
        for name, cls in methods:
            env = BAPEnvironment(normalization=args.normalization)
            env.reset(instance)
            t0 = time.perf_counter()
            if cls is None:
                agent = Agent(env, use_gnn=True)
                agent.model = model
                with torch.no_grad():
                    agent.solve(verbose=0, deterministic=True)
            else:
                cls(env).solve()
            elapsed = time.perf_counter() - t0
            objective, problems = check_solution(env, instance, arrivals_file)
            env_objective = sum(env.objective_function) + instance.objective_offset
            if abs(env_objective - objective) > 1e-6:
                problems.append(f"objective mismatch: env {env_objective} vs schedule {objective}")
            rows.append({"instance": path.name, "method": name, "objective": objective,
                         "time_s": elapsed, "feasible": not problems,
                         "violations": "; ".join(problems[:3])})
        print(path.name, "  ".join(f"{r['method']}={r['objective']:.0f}{'' if r['feasible'] else '(!)'}"
                                   for r in rows[-len(methods):]), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.output_csv, index=False)
    table = df.pivot(index="instance", columns="method", values="objective")[[m for m, _ in methods]]
    gap = (table.div(table["WTSP"], axis=0) - 1) * 100
    print("\nObjective (total service time):")
    print(table.round(0).to_string())
    print("\nGap (%) w.r.t. WTSP, mean per instance group:")
    gap["group"] = gap.index.str.split("-").str[0]
    print(gap.groupby("group").mean().round(2).to_string())
    print(f"\nInfeasible solutions: {int((~df['feasible']).sum())} of {len(df)}")
    if (~df["feasible"]).any():
        print(df[~df["feasible"]][["instance", "method", "violations"]].to_string(index=False))
    print(f"GNN mean time per instance: {df[df['method'] == 'GNN']['time_s'].mean():.2f} s")
    print(f"Saved {args.output_csv}")


if __name__ == "__main__":
    main()
