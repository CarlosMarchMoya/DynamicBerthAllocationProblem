"""
Reconstruct, for every update of the retrained runs, the objective value J of
the training episode from its logged reward.

With skip_streak_penalty = 0 the undiscounted episode reward is exactly
-J / L_i, where L_i is the reference cost of the episode's instance under the
run's normalization. The instance of each update is reproduced exactly:
  - batches come from BAPEnvironment.generador() (deterministic seeds 10001...),
    each batch of 12 is visited visits_per_set = 5 times;
  - before each pass over a batch, train_agent.py shuffles it with
    np.random.shuffle, and np.random is seeded once with the run's seed
    (it is the only use of the global NumPy RNG in training).

The episode rewards are read from results/training/training_curves.npz (the
logged training curves of the 120 runs of the paper) or, with --checkpoint-dir,
from the final_training_data.json files written by train_agent.py
(<checkpoint-dir>/<normalization>/hidden<h>/skip0/seed<s>/).

Writes results/training/objective_per_update.npz (J per update, per run) and
prints a consistency check: with the right instance mapping
J >= lower_bound(instance) for every update.

Run from the repo root:
    python experiments/convergence/reconstruct_objective.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from BAPEnvironment import BAPEnvironment, generador
from BAPInstance import lower_bound

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--curves", type=Path, default=Path("results/training/training_curves.npz"))
parser.add_argument("--checkpoint-dir", type=Path, default=None,
                    help="Read the rewards from the training runs in this directory instead")
parser.add_argument("--output", type=Path, default=Path("results/training/objective_per_update.npz"))
args = parser.parse_args()
OUT = args.output
CURVES = None if args.checkpoint_dir else np.load(args.curves)


def episode_rewards(norm, hidden, seed):
    if args.checkpoint_dir is None:
        return CURVES[f"{norm}_h{hidden}_s{seed}_episode_rewards"].astype(np.float64)
    f = args.checkpoint_dir / norm / f"hidden{hidden}" / "skip0" / f"seed{seed}" / "final_training_data.json"
    return np.array(json.load(open(f))["episode_rewards"], dtype=np.float64)
NORMALIZATIONS = ["fcfs", "spt", "priority", "wtsp", "lower_bound", "none"]
HIDDEN_DIMS = [16, 32, 64, 128]
SEEDS = [20, 42, 123, 456, 789]
NUM_UPDATES, VISITS, BATCH = 10000, 5, 12

num_batches = -(-NUM_UPDATES // (VISITS * BATCH))
gen = generador(visits_per_set=1)
batches = [next(gen) for _ in range(num_batches)]

# Reference cost of every training instance under every normalization
ref = {}
for norm in NORMALIZATIONS:
    arr = np.empty((num_batches, BATCH))
    for b, batch in enumerate(batches):
        for i, inst in enumerate(batch):
            if norm == "none":
                arr[b, i] = 1.0
                continue
            env = BAPEnvironment(normalization=norm)
            env.build_state = False
            env.reset(inst)
            arr[b, i] = env._reference_cost
    ref[norm] = arr
lb = np.array([[max(float(lower_bound(inst)), 1.0) for inst in batch] for batch in batches])
wtsp = ref["wtsp"]


def instance_sequence(seed):
    """(batch index, position in batch) of the instance used at each update."""
    np.random.seed(seed)
    seq = []
    for p in range(-(-NUM_UPDATES // BATCH)):
        order = list(range(BATCH))
        np.random.shuffle(order)
        seq += [(p // VISITS, i) for i in order]
    return np.array(seq[:NUM_UPDATES])


out = {}
worst = 1.0
for norm in NORMALIZATIONS:
    for hidden in HIDDEN_DIMS:
        for seed in SEEDS:
            rewards = episode_rewards(norm, hidden, seed)
            seq = instance_sequence(seed)
            b, i = seq[:, 0], seq[:, 1]
            J = -rewards * ref[norm][b, i]
            out[f"{norm}_h{hidden}_s{seed}"] = J
            worst = min(worst, float(np.min(J / lb[b, i])))
            if norm == "none":
                ratio = J / wtsp[b, i]
                print(f"none h={hidden:<3} s={seed:<3}: J/WTSP p1={np.percentile(ratio, 1):.2f} "
                      f"median={np.median(ratio):.2f} p99={np.percentile(ratio, 99):.2f}")
np.savez_compressed(OUT, **out)
print(f"min over all runs/updates of J / lower_bound = {worst:.4f} (must be >= 1)")
print(f"wrote {OUT} ({len(out)} runs)")
