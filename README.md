# A reinforcement learning approach for the dynamic berth allocation problem

Code, data and results of the paper *A reinforcement learning approach for the dynamic
berth allocation problem* (C. March Moya, F. Schulte, K. Tierney and N. Yorke-Smith).

The agent solves the dynamic and discrete berth allocation problem (BAP) with vessel
priorities and berth-dependent handling times, minimizing the total priority-weighted
service time. The state is a bipartite graph of vessels and berths processed by a graph
neural network (GATv2), the agent selects (vessel, berth) assignments directly and can
postpone its decision with a skip action, and the policy is trained with PPO on rewards
scaled by a reference solution. Since its parameters do not depend on the number of
vessels or berths, a single policy trained on small instances is applied to larger ones.

## Repository structure

```
BAPInstance.py           instances, reading of the instance files, reference solutions
BAPEnvironment.py        simulation environment and graph state
agent.py                 policy network (SingleGNNAgent) and agent
generator.py             instance generator
uncertainty.py           environment with uncertain arrival times
train_agent.py           PPO training
evaluate_all.py          evaluation of the agent and of the dispatching rules (FCFS, SPT, Priority, WTSP)
evaluate_uncertainty.py  evaluation under arrival-time uncertainty
solve_gurobi.py          Gurobi, sequencing (big-M) formulation
solve_gurobi_gspp.py     Gurobi, generalized set partitioning (GSPP) formulation
paper_results.ipynb      Tables 3-9 and Figures 3-4 of the paper from results/
experiments/
  validation/            generation of the validation set and dispatching rules on it
  uncertainty/           instances with uncertain arrivals and Table 8
  benchmark/             benchmark instances of Kramer et al. (2019) and Table 7
  convergence/           objective value of the training episodes (Figure 3)
  lv2024/                re-implementation of the DQN of Lv et al. (2024) (Table 6, Appendix B)
  anticipation/          anticipatory decisions: policy with and without skip (Table 9)
data/
  instances/test/        2700 test instances
  instances/validation/  102 validation instances
  benchmark/             20 benchmark instances of Kramer et al. (2019)
checkpoints/
  best_model.pth         selected configuration (reference solution: lower bound,
                         hidden dimension 64, seed 20)
results/                 results reported in the paper (see below)
```

## Installation

Python 3.11 or later. Install the dependencies with

```bash
pip install -r requirements.txt
```

PyTorch Geometric may require a specific installation command for your platform and
PyTorch version; see its documentation. Gurobi (`gurobipy`) is only needed for
`solve_gurobi.py` and `solve_gurobi_gspp.py` and requires a Gurobi license; the scripts use
the license configured on the machine. All experiments of the paper were run on CPU.

All commands below are run from the root of the repository.

## Data

### Instance format

Each instance is a text file: the first line is the number of vessels, then one line per
vessel `id arrival_time 0 [h_1, ..., h_B] priority 0` with the handling time at every
berth, and the last line is the number of berths. In the instances with uncertain arrivals,
the third column holds the announced arrival time (ETA) and the last one the original
vessel id.

### Generating the instances

The instances used in the paper are included in `data/`. They can be regenerated with

```bash
# test set: Vessels in {80, 100, 120}, berths in {5, 10, 15}, C in {0.5, 1, 2},
# 100 instances per combination (seeds 43-2742)
python generator.py --test-set --num-instances 100 --seed 42 --legacy-rng --output data/instances/test

# validation set: (10 vessels, 3 berths) and (30 vessels, 5 berths), C in {0.5, 1, 2},
# 17 instances per combination (seeds 200000001-200000102)
python experiments/validation/generate_validation.py
```

The test set was generated with NumPy's legacy global random number generator
(`--legacy-rng`); the validation and training instances use `numpy.random.default_rng`.
Both commands reproduce the files in `data/` exactly. The training instances are generated
on the fly during training (`BAPEnvironment.generador`, seeds 10001-12004).

The benchmark instances in `data/benchmark` are those of Kramer, Lalla-Ruiz, Iori and Voß
(2019), *Novel formulations and modeling enhancements for the dynamic berth allocation
problem*, European Journal of Operational Research 278(1), 170-185.

## Pre-trained model

`checkpoints/best_model.pth` is the configuration selected on the validation set and used
in all the experiments of the paper. To evaluate it on the test set:

```bash
python evaluate_all.py --weights checkpoints/best_model.pth --hidden-dim 64 --num-layers 3 \
    --input-dir data/instances/test --normalization lower_bound --seed 20 \
    --agent-only --no-artifacts --output-csv results/test/agents/Agent_lower_bound_hidden64_skip0_seed20.csv
```

`--normalization` must be the reference solution the agent was trained with, since it also
scales one of the features of the state. Without `--agent-only`, the dispatching rules are
evaluated as well. The result files store, for every instance, the priority-weighted
waiting and handling costs and the objective value divided by the number of vessels.

## Reproducing the experiments

### Training (Section 6.2 and Table 3)

The selected configuration is trained with

```bash
python train_agent.py --generator --num-updates 10000 --visits-per-set 5 \
    --hidden-dim 64 --num-layers 3 --learning-rate 1e-4 --gamma 1.0 --gae-lambda 0.95 \
    --ppo-epochs 4 --clip-epsilon 0.2 --value-coef 0.5 --entropy-coef 0.01 --max-grad-norm 0.5 \
    --normalization lower_bound --skip-streak-penalty 0 --seed 20 \
    --validation-dir data/instances/validation --validate-every 10 --save-every 1000 \
    --checkpoint-dir checkpoints/sweep/lower_bound/hidden64/skip0/seed20 --device cpu
```

`best_model_val.pth` in the checkpoint directory is the model with the highest mean reward
on the validation set. The hyperparameter study of Section 6.4 trains 120 configurations:
`--normalization` in {`fcfs`, `spt`, `priority`, `wtsp`, `lower_bound`, `none`},
`--hidden-dim` in {16, 32, 64, 128} and `--seed` in {20, 42, 123, 456, 789}, with the other
arguments as above. Each run takes between 4.5 and 6 hours on 16 CPU cores.

### Evaluation and configuration selection (Sections 6.4-6.7, Tables 3-5, Figures 3-4)

Each trained configuration is evaluated on the validation and test sets with
`evaluate_all.py --agent-only` as above, writing one file per configuration to
`results/validation/agents/` and `results/test/agents/`
(`Agent_<normalization>_hidden<h>_skip0_seed<s>.csv`). The dispatching rules are evaluated
with

```bash
python experiments/validation/compute_heuristics.py   # results/validation/heuristics.csv
```

and, on the test set, with `evaluate_all.py` without `--agent-only`. Gurobi is run on every
instance with

```bash
python solve_gurobi.py --instance-file <instance> --timeout 1800 --result-dir <dir>        # sequencing formulation
python solve_gurobi_gspp.py --instance-file <instance> --timeout 1800 --result-dir <dir>   # GSPP formulation
```

The objective value of the training episodes (Figure 3) is reconstructed from the logged
rewards with

```bash
python experiments/convergence/reconstruct_objective.py
```

Finally, `paper_results.ipynb` selects the configuration on the validation set and shows
Tables 3-9 and Figures 3-4 from the files in `results/`:

```bash
jupyter nbconvert --to notebook --execute paper_results.ipynb
```

### Comparison with Lv et al. (2024) (Section 6.8, Table 6, Appendix B)

```bash
cd experiments/lv2024
python trainer.py --num-berths 5 --normalization none --hidden-dims 256 128 --lr 1e-4 \
    --epsilon-decay 0.999 --seed 20 --checkpoint-dir checkpoints_lv/berths5
python eval_lv.py --num-berths 5 --checkpoint <checkpoint> --instances-dir ../../data/instances/test \
    --agent-only --output-csv <shard>.csv
```

The hyperparameter search (720 runs) and the selected configuration of each number of
berths are described in Appendix B. `results/test/lv2024_dqn.csv.gz` contains the test
results of all the runs, one column per run.

### Benchmark instances (Section 6.9, Table 7)

```bash
python experiments/benchmark/evaluate_dbap.py      # Ours and the dispatching rules -> results/benchmark/results_dbap.csv
python solve_gurobi_gspp.py --instance-file data/benchmark/<instance> --format dbap --timeout 1800 \
    --result-dir results/benchmark/gspp
python experiments/benchmark/compute_bks_gaps.py   # Table 7
```

`results/benchmark/benchmark_table.csv` combines these results with the best known upper and
lower bounds reported in the literature.

### Arrival-time uncertainty (Section 6.10, Table 8)

```bash
# realized instances: 900 test instances with C = 1 x 3 distributions x 3 levels
python experiments/uncertainty/generate_uncertain_instances.py

# policies retrained with uncertain arrivals (one per distribution and level)
python train_agent.py <arguments of the selected configuration> \
    --arrival-noise normal --noise-beta 3 --noise-seed 1000 \
    --checkpoint-dir checkpoints/uncertainty/normal/beta3

# evaluation (and reference without uncertainty) and Table 8
python evaluate_uncertainty.py --workers 8 --base-dir data/instances/test
python experiments/uncertainty/make_uncertainty_table.py
```

The levels are `--noise-beta` in {1, 3, 10}, the standard deviation of the arrival
deviations in multiples of the mean time between arrivals of the instance, and the
distributions `--arrival-noise` in {`normal`, `uniform`, `skewed`}; the runs of the paper
use `--noise-seed` 1000 + 3 * (distribution index) + (level index).

### Anticipatory decisions (Section 6.11, Table 9)

```bash
# Ours with and without the skip action on the test set
python experiments/anticipation/anticipation.py --workers 8
# the same on the instances with uncertain arrivals (Ours with ETAs and Known)
python experiments/anticipation/anticipation.py --workers 8 --uncertain-dir data/instances/uncertainty \
    --out results/anticipation/anticipation_uncertainty.csv
python experiments/anticipation/make_anticipation_table.py
```

Without skip, the skip action is masked whenever an assignment is available, so the same
policy always assigns as soon as possible (it is not retrained).

## Results

| Paper | Files |
|---|---|
| Table 3, selection | `results/validation/agents/` (120 configurations), `results/validation/heuristics.csv` |
| Table 4 | `results/validation/gspp/` (optimal solutions), `results/validation/gurobi_sequencing/`, `results/validation/heuristics.csv` |
| Table 5 | `results/test/agents/`, `results/test/heuristics_gurobi.csv`, `results/test/gspp_model_size.csv` |
| Table 6 | `results/test/lv2024_dqn.csv.gz` |
| Table 7 | `results/benchmark/` |
| Table 8 | `results/uncertainty/results_uncertainty.csv`, `results/uncertainty/results_no_uncertainty.csv`; stress test with larger deviations: `results/uncertainty/results_stress_test.csv` |
| Table 9 | `results/anticipation/anticipation_test.csv`, `results/anticipation/anticipation_uncertainty.csv` |
| Figure 3 | `results/training/training_curves.npz` (episode and validation rewards of the 120 runs), `results/training/objective_per_update.npz` |
| Figure 4 | `results/test/agents/` |

In the result files of `evaluate_all.py`, each cell is `[(waiting_cost, handling_cost), objective / number of vessels]`;
the objective value is `waiting_cost + handling_cost`.

## Citation

```bibtex
@article{marchmoya2026rlbap,
  title   = {A reinforcement learning approach for the dynamic berth allocation problem},
  author  = {March Moya, Carlos and Schulte, Frederik and Tierney, Kevin and Yorke-Smith, Neil},
  year    = {2026}
}
```

## References

The benchmark instances in `data/benchmark` are publicly available and were introduced in:

Kramer, A., Lalla-Ruiz, E., Iori, M., & Voß, S. (2019). Novel formulations and modeling
enhancements for the dynamic berth allocation problem. *European Journal of Operational
Research*, 278(1), 170-185.
