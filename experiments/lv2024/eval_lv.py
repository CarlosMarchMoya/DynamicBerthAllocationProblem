"""
Evaluate a trained DQN policy against the paper's 5 rule-based heuristics
(and a uniform-random policy mix) on real BAP instances -- either freshly
generated held-out instances (original behavior), or, with --instances-dir,
the SAME test set used to evaluate our agent (data/instances/test,
Vessels={80,100,120} x Berths={5,10,15} x C={0.5,1,2}), filtered to this checkpoint's num_berths, for a direct,
apples-to-apples comparison.

Usage (synthetic held-out instances):
    python eval_lv.py --num-berths 5 \
        --checkpoint checkpoints_lv/berths5/ckpt_final_berths5.pt --num-instances 30

Usage (test instances of the paper, agent-only CSV output, one per trained run):
    python eval_lv.py --num-berths 5 --checkpoint <ckpt.pt> \
        --instances-dir ../../data/instances/test --agent-only \
        --output-csv results_shards_lv_sweep/Agent_berths5_wtsp_hidden256-128_lr1e-4_eps0.99_seed42.csv
"""
import argparse
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from environment import LvBAPEnvironment, generate_instance_exponential, ACTION_NUMBER
from BAPInstance import BAPInstance
from model import QNetwork
from agent import LvAgent

HEURISTIC_NAMES = ["WFCFS", "WECT", "WEDD", "SPTGI", "GISPT"]

# Same convention as scripts/merge_sweep_shards.py in the main repo, so
# instance filenames parse the same way: instance_<id>_<V>v<B>b_C<tag>_r<rep>.txt
INSTANCE_RE = re.compile(r"_(\d+)v(\d+)b_(C\w+?)(?:_r\d+)?\.txt")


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


def load_test_set_instances(instances_dir: str, num_berths: int):
    """
    Returns {(num_vessels, congestion): [(filename, BAPInstance), ...]} for
    every .txt file in instances_dir whose berths component matches num_berths.
    """
    groups = {}
    for path in sorted(Path(instances_dir).glob("*.txt")):
        num_vessels, berths, congestion = parse_instance_name(path.name)
        if berths != num_berths:
            continue
        groups.setdefault((num_vessels, congestion), []).append(
            (path.name, BAPInstance.from_file(str(path)))
        )
    return groups


def run_episode(env, instance, action_fn):
    """
    Returns (waiting_cost, handling_cost, mean_wait): waiting_cost/handling_cost
    are priority-weighted sums (same convention as BAPEnvironment.objective_function
    in the main repo -- their sum is the total priority*(waiting+handling) cost),
    kept separate so callers can reconstruct the same '[(waiting, handling),
    normalized]' cell format used by results/test/heuristics_gurobi.csv.
    """
    instance.reset()
    state = env.reset(instance)
    done = False
    while not done:
        action = action_fn(state)
        state, _, done, _ = env.step(action)
    waiting_cost = sum(v.priority * v.waiting_time for v in env.instance.Vessels)
    handling_cost = sum(
        v.priority * v.handling_times[v.berth_assigned] for v in env.instance.Vessels
    )
    mean_wait = np.mean([v.waiting_time for v in env.instance.Vessels])
    return waiting_cost, handling_cost, mean_wait


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-berths", type=int, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[512, 256, 128],
                        help="Must match the checkpoint's own --hidden-dims from "
                             "training, or loading the state_dict will fail")

    # Real test-set mode
    parser.add_argument("--instances-dir", type=str, default=None,
                        help="If set, evaluate on this directory's instances "
                             "(filtered to --num-berths) instead of generating "
                             "fresh synthetic ones")
    parser.add_argument("--agent-only", action="store_true",
                        help="Skip the 5 heuristics + random-mix baselines and "
                             "only evaluate the DQN -- they don't depend on the "
                             "checkpoint, so a sweep over many checkpoints should "
                             "compute them once separately instead of per task")
    parser.add_argument("--output-csv", type=str, default=None,
                        help="If set, write a long-format CSV (one row per "
                             "instance x method) instead of only printing")

    # Synthetic held-out mode (original behavior)
    parser.add_argument("--vessel-sizes", type=int, nargs="+", default=[80, 100, 120])
    parser.add_argument("--congestion-levels", type=float, nargs="+", default=[0.5, 1, 2])
    parser.add_argument("--num-instances", type=int, default=10,
                        help="Held-out instances per (num_vessels, C) combination "
                             "(synthetic mode only)")
    parser.add_argument("--eval-seed", type=int, default=99999)
    args = parser.parse_args()

    env = LvBAPEnvironment(num_berths=args.num_berths)

    model = QNetwork(input_dim=env.state_dim, output_dim=ACTION_NUMBER, hidden_dims=tuple(args.hidden_dims))
    optimizer = torch.optim.Adam(model.parameters())
    agent = LvAgent(model=model, optimizer=optimizer, device="cpu")
    agent.load_model(args.checkpoint)

    def dqn_action(state):
        return agent.select_action(state, deterministic=True)

    methods = [("DQN", dqn_action)]
    if not args.agent_only:
        for h_idx, h_name in enumerate(HEURISTIC_NAMES):
            methods.append((h_name, (lambda s, a=h_idx: a)))
        random.seed(0)
        methods.append(("Random-mix", lambda s: random.randint(0, ACTION_NUMBER - 1)))

    rows = []

    if args.instances_dir is not None:
        groups = load_test_set_instances(args.instances_dir, args.num_berths)
        if not groups:
            raise FileNotFoundError(
                f"No instances with berths={args.num_berths} found in {args.instances_dir}"
            )
        print(f"\n=== berths={args.num_berths}, checkpoint={args.checkpoint} "
              f"(real instances from {args.instances_dir}) ===")

        for (num_vessels, c), files in sorted(groups.items()):
            results = {}
            for name, action_fn in methods:
                costs = []
                for fname, inst in files:
                    waiting_cost, handling_cost, mean_wait = run_episode(env, inst, action_fn)
                    cost = waiting_cost + handling_cost
                    costs.append(cost)
                    rows.append({
                        "instance": fname, "num_vessels": num_vessels,
                        "num_berths": args.num_berths, "congestion": c,
                        "method": name, "waiting_cost": waiting_cost,
                        "handling_cost": handling_cost, "cost": cost,
                        "normalized": cost / num_vessels, "mean_wait": mean_wait,
                    })
                results[name] = (np.mean(costs), np.std(costs))

            print(f"\n--- V={num_vessels}, B={args.num_berths}, C={c} "
                  f"({len(files)} instances) ---")
            print(f"{'Method':<12}{'Mean cost':>14}{'Std cost':>12}")
            for name, (mc, sc) in sorted(results.items(), key=lambda kv: kv[1][0]):
                print(f"{name:<12}{mc:>14.2f}{sc:>12.2f}")

    else:
        print(f"\n=== berths={args.num_berths}, checkpoint={args.checkpoint} "
              f"({args.num_instances} held-out synthetic instances per config, "
              f"seed={args.eval_seed}) ===")

        for num_vessels in args.vessel_sizes:
            for c in args.congestion_levels:
                instances = []
                for i in range(args.num_instances):
                    seed = args.eval_seed + hash((num_vessels, c, i)) % 1_000_000
                    txt = generate_instance_exponential(
                        num_vessels=num_vessels, num_berths=args.num_berths, seed=seed, C=c,
                    )
                    fname = f"synthetic_{num_vessels}v{args.num_berths}b_C{c}_r{i}"
                    instances.append((fname, BAPInstance.from_txt(txt)))

                results = {}
                for name, action_fn in methods:
                    costs = []
                    for fname, inst in instances:
                        waiting_cost, handling_cost, mean_wait = run_episode(env, inst, action_fn)
                        cost = waiting_cost + handling_cost
                        costs.append(cost)
                        rows.append({
                            "instance": fname, "num_vessels": num_vessels,
                            "num_berths": args.num_berths, "congestion": c,
                            "method": name, "waiting_cost": waiting_cost,
                            "handling_cost": handling_cost, "cost": cost,
                            "normalized": cost / num_vessels, "mean_wait": mean_wait,
                        })
                    results[name] = (np.mean(costs), np.std(costs))

                print(f"\n--- V={num_vessels}, B={args.num_berths}, C={c} ---")
                print(f"{'Method':<12}{'Mean cost':>14}{'Std cost':>12}")
                for name, (mc, sc) in sorted(results.items(), key=lambda kv: kv[1][0]):
                    print(f"{name:<12}{mc:>14.2f}{sc:>12.2f}")

    if args.output_csv:
        out_path = Path(args.output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"\nWrote {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
