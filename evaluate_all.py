
"""
Heuristic agents for Experiment 23.
Priority-based dispatching rules for BAP with waiting_time * priority objective.
"""

import sys
import os

# Must be set before `import torch` (and before any BLAS lib initializes its own
# thread pool): each ProcessPoolExecutor worker below is a full process running
# its own copy of the model. Left unset, PyTorch/MKL/OpenBLAS each default to
# using every visible core for intra-op math, so N worker processes each spin
# up ~N threads -- N^2 threads contending for the N available CPUs (e.g. 16
# workers x 16 threads = ~256 threads on 16 cores). Parallelism here comes from
# one instance per process, so each
# process's own math should stay single-threaded.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import json
import multiprocessing
import torch
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed

torch.set_num_threads(1)

from agent import Agent, SingleGNNAgent

class DispatchingRuleAgent:
    """Base class for all dispatching rule agents"""
    def __init__(self, environment):
        self.environment = environment
        self.action_log = []  # Store actions taken during solving

    def solve(self, verbose=0, deterministic=True):
        # Dispatching rules read the environment directly, never the state graph
        build_state = self.environment.build_state
        self.environment.build_state = False
        terminated = False
        step_counter = 0
        
        # Clear action log for new solve
        self.action_log = []
        
        while not terminated:
            # Record current time before action
            current_time = self.environment.state.current_time
            
            action = self.select_action(self.environment)
            if action is None:
                if not self.environment.is_done():
                    # No vessel has arrived yet, or no compatible (vessel, free berth)
                    # pair exists: wait for the next event
                    _, _, terminated, _ = self.environment.step((-1, 0))
                    continue
                break
            
            # Record action details
            vessel_idx, berth_id = action
            vessel = self.environment.arrived_vessels[vessel_idx]
            
            action_record = {
                'step':                  step_counter,
                'current_time':          current_time,
                'vessel_idx':            vessel_idx,
                'berth_id':              berth_id,
                'num_arrived_vessels':   len(self.environment.arrived_vessels),
                'num_to_arrive_vessels': len(self.environment.to_arrive_vessels),
                'action_type':           'assign',
                'vessel_id':             vessel.id,
                'vessel_arrival_time':   vessel.arrival_time,
                'vessel_priority':       vessel.priority,
                'handling_time':         vessel.handling_times[berth_id],
            }
            
            state, reward, terminated, _ = self.environment.step(action)
            
            # Record post-action information
            action_record['reward']              = reward
            action_record['new_current_time']    = self.environment.state.current_time
            action_record['vessel_start_time']   = vessel.start_time
            action_record['vessel_end_time']     = vessel.end_time
            action_record['vessel_waiting_time'] = vessel.waiting_time
            
            self.action_log.append(action_record)
            step_counter += 1

        self.environment.build_state = build_state
        if verbose == 2:
            self.environment.plot_internal_solution()

        return self.environment
    
    def select_action(self, state):
        """Override this method in subclasses to implement specific dispatching rules"""
        raise NotImplementedError("Subclasses must implement select_action()")
    
    def save_action_log(self, filepath):
        """Save the action log to a JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.action_log, f, indent=2)
        return filepath


def plot_gantt_chart(env, agent_name, instance_name, output_dir='gantt_charts'):
    """
    Generate and save a Gantt chart for the solution.
    
    Args:
        env: BAPEnvironment with solved instance
        agent_name: Name of the agent (for title and filename)
        instance_name: Name of the instance (for title and filename)
        output_dir: Directory to save the charts (default: 'gantt_charts')
    """
    # Create output directory if it doesn't exist
    agent_dir = os.path.join(output_dir, agent_name)
    os.makedirs(agent_dir, exist_ok=True)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Get all scheduled vessels
    scheduled_vessels = env.scheduled_finished + env.scheduled_processing
    
    # Get number of berths
    num_berths = env.instance.num_berths
    
    # Plot each vessel
    colors = plt.cm.Set3.colors  # Use a colormap for variety
    for vessel in scheduled_vessels:
        if vessel.berth_assigned is not None:
            berth_id = vessel.berth_assigned
            duration = vessel.end_time - vessel.start_time
            color = colors[vessel.id % len(colors)]
            
            # Plot the bar
            ax.barh(berth_id, duration, left=vessel.start_time, height=0.6,
                   alpha=0.8, edgecolor='black', linewidth=1, color=color)
            
            # Add vessel ID label in the middle
            ax.text(vessel.start_time + duration/2, berth_id, f'V{vessel.id + 1}',
                   ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Configure axes
    ax.set_yticks(range(num_berths))
    ax.set_yticklabels([f'Berth {i+1}' for i in range(num_berths)])
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Berth', fontsize=12)
    
    # Calculate objective components
    total_waiting, total_handling = env.objective_function
    total_cost = total_waiting + total_handling
    num_vessels = len(env.Vessels)
    normalized_cost = total_cost / num_vessels if num_vessels > 0 else 0
    
    # Title with metrics
    title = f'{agent_name} - {instance_name}\n'
    title += f'Objective: {total_cost:.2f} (Waiting: {total_waiting:.2f}, Handling: {total_handling:.2f})\n'
    title += f'Normalized: {normalized_cost:.2f}'
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Save figure
    instance_base = instance_name.replace('.txt', '')
    output_path = os.path.join(agent_dir, f'{instance_base}.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    return output_path


class FCFSAgent(DispatchingRuleAgent):
    """First Come First Served - assigns vessels in arrival order"""
    def select_action(self, state):
        # arrived_vessels, to_arrive_vector, berth_assigned_vessel, terminated = state
        arrived_vessels = self.environment.arrived_vessels
        to_arrive_vector = self.environment.to_arrive_vessels
        berth_assigned_vessel = self.environment.vessel_to_berth

        if not arrived_vessels:
            return None
        # First arrived vessel with a compatible free berth, at its fastest such berth
        for vessel_idx, vessel in enumerate(arrived_vessels):
            min_time = 2**32
            best_berth = None
            for berth in self.environment.instance.Berths:
                if vessel.handling_times[berth.id] < min_time and berth_assigned_vessel[berth.id] is None \
                        and vessel.compatible[berth.id]:
                    min_time = vessel.handling_times[berth.id]
                    best_berth = berth
            if best_berth is not None:
                return (vessel_idx, best_berth.id)
        return None

class SPTAgent(DispatchingRuleAgent):
    """Shortest Processing Time first - considers berth-specific processing times"""
    def select_action(self, state):

        arrived_vessels = self.environment.arrived_vessels
        to_arrive_vector = self.environment.to_arrive_vessels
        berth_assigned_vessel = self.environment.vessel_to_berth

        if not arrived_vessels:
            return None
        
        # Find the best (vessel, berth) combination with shortest processing time
        best_action = None
        min_processing_time = float('inf')
        
        for vessel_idx, vessel in enumerate(arrived_vessels):
            for berth in self.environment.instance.Berths:
                if berth_assigned_vessel[berth.id] is None and vessel.compatible[berth.id]:
                    processing_time = vessel.handling_times[berth.id]
                    if processing_time < min_processing_time:
                        min_processing_time = processing_time
                        best_action = (vessel_idx, berth.id)
        
        return best_action

class PriorityAgent(DispatchingRuleAgent):
    """Use a 'priority' attribute on vessels (higher = earlier)"""
    def select_action(self, state):

        arrived_vessels = self.environment.arrived_vessels
        to_arrive_vector = self.environment.to_arrive_vessels
        berth_assigned_vessel = self.environment.vessel_to_berth

        if not arrived_vessels:
            return None
        # Highest-priority arrived vessel among those with a compatible free berth
        candidates = [
            (idx, v) for idx, v in enumerate(arrived_vessels)
            if any(berth_assigned_vessel[b.id] is None and v.compatible[b.id]
                   for b in self.environment.instance.Berths)
        ]
        if not candidates:
            return None
        vessel_idx, vessel = max(candidates, key=lambda iv: getattr(iv[1], "priority", 0))
        min_berth_id = None
        min_handling_time = float('inf')
        for berth in self.environment.instance.Berths:
            if berth_assigned_vessel[berth.id] is None and vessel.compatible[berth.id]:
                handling_time = vessel.handling_times[berth.id]
                if handling_time < min_handling_time:
                    min_handling_time = handling_time
                    min_berth_id = berth.id
        if min_berth_id is not None:
            return (vessel_idx, min_berth_id)
        return None

class WTSPAgent(DispatchingRuleAgent):
    """
    Weighted Time Slack Priority (WTSP) agent.
    Prioritizes vessels based on: priority and processing time
    Good for waiting_time * priority objective.
    """  
    def select_action(self, state):

        arrived_vessels = self.environment.arrived_vessels
        to_arrive_vector = self.environment.to_arrive_vessels
        berth_assigned_vessel = self.environment.vessel_to_berth
        if not arrived_vessels:
            return None
        max_weighted_priority = -float('inf')
        vessel_action = None
        for vessel_idx, vessel in enumerate(arrived_vessels):
            for berth in self.environment.instance.Berths:
                if berth_assigned_vessel[berth.id] is None and vessel.compatible[berth.id]:
                    weighted_priority = vessel.priority / vessel.handling_times[berth.id]
                    if weighted_priority > max_weighted_priority:
                        max_weighted_priority = weighted_priority
                        vessel_action = vessel_idx
                        selected_berth_id = berth.id 
        if vessel_action is None:
            return None
        return vessel_action, selected_berth_id


# ── Parallel evaluation helpers ───────────────────────────────────────────────
# These functions are defined at module level so they are picklable and can be
# sent to worker processes by ProcessPoolExecutor.

_WORKER_MODEL = None   # populated once per worker process by _worker_init


def _worker_init(weights_path: str, hidden_dim: int, num_layers: int, device_str: str):
    """
    Initialiser called ONCE per worker process when the pool is created.
    Loads the GNN model into a module-level global so every task handled by the
    same worker reuses the already-loaded weights (avoids repeated disk I/O).
    """
    import torch, matplotlib
    torch.set_num_threads(1)  # belt-and-suspenders: see module-level comment on thread oversubscription
    matplotlib.use('Agg')   # headless backend — safe on servers and in subprocesses
    global _WORKER_MODEL
    from agent import SingleGNNAgent

    model = SingleGNNAgent(
        vessel_features_dim=4,
        berth_features_dim=3,
        edge_features_dim=6,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    )
    ckpt  = torch.load(weights_path, map_location=device_str)
    state = ckpt.get('agent_state_dict') or ckpt.get('model_state_dict') or ckpt
    model.load_state_dict(state)
    model.to(device_str)
    model.eval()
    _WORKER_MODEL = model


def _eval_one(task):
    """
    Evaluate a single (instance, agent) pair. Runs inside a worker process.

    Args:
        task: (instance_path, agent_name, action_logs_dir, input_dir, save_artifacts,
               normalization)

    Returns:
        (instance_name, [objective_tuple, normalised_cost])
    """
    import os
    instance_path, agent_name, action_logs_dir, input_dir, save_artifacts, normalization = task
    instance_name = os.path.basename(instance_path)

    from BAPInstance import BAPInstance
    from BAPEnvironment import BAPEnvironment
    from agent import Agent

    instance = BAPInstance.from_file(instance_path)
    # the reference solution scales the waiting-cost edge feature, so the agent
    # must be evaluated with the normalization it was trained with
    env      = BAPEnvironment(instance_directory=None, generator=False,
                              normalization=normalization)
    env.reset(instance)

    if agent_name.startswith('Agent'):
        agent       = Agent(env, use_gnn=True)
        agent.model = _WORKER_MODEL
    else:
        _cls_map = {
            'FCFS':     FCFSAgent,
            'SPT':      SPTAgent,
            'Priority': PriorityAgent,
            'WTSP':     WTSPAgent,
        }
        agent = _cls_map[agent_name](env)

    agent.solve(verbose=0, deterministic=True)

    if save_artifacts:
        # Save action log
        try:
            agent_log_dir = os.path.join(action_logs_dir, agent_name)
            os.makedirs(agent_log_dir, exist_ok=True)
            log_path = os.path.join(
                agent_log_dir,
                instance_name.replace('.txt', '') + '_actions.json',
            )
            agent.save_action_log(log_path)
        except Exception:
            pass

        # Gantt chart
        try:
            plot_gantt_chart(env, agent_name, instance_name, input_dir)
        except Exception:
            pass

    result = [env.objective_function, sum(env.objective_function) / len(env.Vessels)]
    return instance_name, result


if __name__ == '__main__':
    # Test agents
    from BAPEnvironment import BAPEnvironment
    from BAPInstance import BAPInstance
    import os
    import pandas as pd
    import argparse
    from tqdm import tqdm

    parser = argparse.ArgumentParser(
        description='Evaluate trained DualGNN agent on BAP instances'
    )
    parser.add_argument(
        '--weights',
        type=str,
        required=True,
        help='Path to trained model weights (.pth file)'
    )
    parser.add_argument(
        '--hidden-dim',
        type=int,
        default=64,
        help='Hidden dimension of the model (default: 64)'
    )
    parser.add_argument(
        '--num-layers',
        type=int,
        default=3,
        help='Number of GNN layers (default: 3)'
    )
    parser.add_argument(
        '--input-dir',
        type=str,
        help='Directory containing BAP instance files (default: second-set/)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['auto', 'cuda', 'mps', 'cpu'],
        help='Device to use for evaluation: auto (default), cuda, mps, or cpu'
    )
    parser.add_argument(
        '--agent-only',
        action='store_true',
        help='Only evaluate the Agent column; reuse existing heuristic columns from the CSV if it exists'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=os.cpu_count() or 1,
        help='Number of parallel worker processes (default: cpu_count). '
             'Use 1 to disable parallelism.'
    )
    parser.add_argument(
        '--normalization',
        type=str,
        default='wtsp',
        choices=['wtsp', 'fcfs', 'spt', 'priority', 'lower_bound', 'none'],
        help='Normalization used when training the agent (default: wtsp). '
             'Sets the Agent column name in the CSV, e.g. Agent_wtsp.'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Training seed of this checkpoint. When given, it is appended to the '
             'Agent column name (Agent_{normalization}_seed{seed}) so that results '
             'from different seeds of the same normalization never overwrite each '
             'other in the CSV.'
    )
    parser.add_argument(
        '--output-csv',
        type=str,
        default=None,
        help='Write this run\'s results to a standalone "shard" CSV instead of '
             'merging into the shared heuristic_results CSV. Use this when launching '
             'many combinations in parallel (e.g. a Slurm array) to avoid a '
             'read-modify-write race on the shared file; merge shards afterwards '
             'with scripts/merge_agent_shards.py.'
    )
    parser.add_argument(
        '--no-artifacts',
        action='store_true',
        help='Skip saving per-instance action logs and Gantt charts; only compute '
             'the objective values needed for the CSV. Recommended for large '
             'seed x normalization sweeps to avoid generating tens of thousands of '
             'files.'
    )
    parser.add_argument(
        '--no-tqdm',
        action='store_true',
        help='Disable tqdm progress bar and print a plain log line every 10%% of '
             'instances instead. Useful on Slurm, where tqdm\'s carriage-return '
             'updates get emitted as separate lines and flood the .err log.'
    )

    args = parser.parse_args()
    agent_col_name = f'Agent_{args.normalization}'
    if args.seed is not None:
        agent_col_name += f'_seed{args.seed}'
        torch.manual_seed(args.seed)

    # Determine device
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    model = SingleGNNAgent(
        vessel_features_dim=4,
        berth_features_dim=3,
        edge_features_dim=6,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers
    )
    
    # Load checkpoint (PPO format or old format)
    checkpoint = torch.load(args.weights, map_location=device)
    if isinstance(checkpoint, dict) and 'agent_state_dict' in checkpoint:
        # PPO format: load only agent weights
        model.load_state_dict(checkpoint['agent_state_dict'])
        print("Loaded PPO checkpoint (agent_state_dict)")
    else:
        # Old format or direct state_dict
        model.load_state_dict(checkpoint)
        print("Loaded checkpoint (direct state_dict)")
    
    model.to(device)
    model.eval()

    database = {instance_name: {} for instance_name in os.listdir(args.input_dir) if instance_name.endswith('.txt')}
    
    # ----------------------------------------------------------------
    # Load solver results from existing action_logs (Gurobi / OrTools)
    # if those folders exist — they are often deleted after evaluation.
    # ----------------------------------------------------------------
    solver_sources = [
        ('Gurobi',  os.path.join(args.input_dir, 'action_logs', 'Gurobi')),
        ('OrTools', os.path.join(args.input_dir, 'action_logs', 'OrTools')),
    ]
    for solver_name, solver_logs_dir in solver_sources:
        if not os.path.isdir(solver_logs_dir):
            continue
        json_files = [f for f in os.listdir(solver_logs_dir) if f.endswith('_actions.json')]
        if not json_files:
            continue
        print(f"Found {len(json_files)} action logs for {solver_name} in '{solver_logs_dir}' — loading results.")
        for json_file in json_files:
            # Recover instance name: strip trailing '_actions' before the extension
            instance_base = json_file[:-len('_actions.json')]  # e.g. 'instance_1_10v3b_C05'
            instance_name = instance_base + '.txt'
            if instance_name not in database:
                continue
            with open(os.path.join(solver_logs_dir, json_file)) as f:
                log = json.load(f)
            waiting_cost  = sum(e['vessel_waiting_time'] * e['vessel_priority'] for e in log)
            handling_cost = sum(e['handling_time']       * e['vessel_priority'] for e in log)
            num_vessels   = len(log)
            normalized    = (waiting_cost + handling_cost) / num_vessels if num_vessels else 0.0
            # All entries share the same optimal flag; fall back to True if key missing
            is_optimal    = all(e.get('optimal', True) for e in log)
            marker        = '' if is_optimal else '*'
            database[instance_name][solver_name] = [
                (waiting_cost, handling_cost), f"{normalized}{marker}"
            ]

    # If --agent-only, load existing CSV and reuse heuristic columns
    csv_path = os.path.join(args.input_dir, f'heuristic_results_{args.input_dir}.csv')
    if args.agent_only:
        if os.path.exists(csv_path):
            import pandas as pd
            existing_df = pd.read_csv(csv_path, index_col=0)
            heuristic_cols = ['FCFS', 'SPT', 'Priority', 'WTSP']
            for instance_name in database:
                if instance_name in existing_df.index:
                    for col in heuristic_cols:
                        if col in existing_df.columns:
                            database[instance_name][col] = existing_df.loc[instance_name, col]
            print(f"Reusing heuristic columns from existing CSV: {csv_path}")
        else:
            print(f"Warning: --agent-only specified but no existing CSV found at {csv_path}. Heuristic columns will be empty.")

    # Create action_logs directory
    action_logs_dir = os.path.join(args.input_dir, 'action_logs')
    os.makedirs(action_logs_dir, exist_ok=True)

    agents_to_run = (
        [(agent_col_name, Agent)]
        if args.agent_only
        else [
            ('FCFS', FCFSAgent),
            ('SPT', SPTAgent),
            ('Priority', PriorityAgent),
            ('WTSP', WTSPAgent),
            (agent_col_name, Agent),
        ]
    )

    for agent_name, AgentClass in agents_to_run:
        print(f"\n{'='*60}")
        print(f"Evaluating {agent_name}  ({args.workers} worker(s))")
        print(f"{'='*60}")

        # Pre-create agent log dir in the main process to avoid race conditions
        if not args.no_artifacts:
            os.makedirs(os.path.join(action_logs_dir, agent_name), exist_ok=True)

        instance_paths = sorted(
            os.path.join(args.input_dir, f)
            for f in os.listdir(args.input_dir)
            if f.endswith('.txt')
        )
        tasks = [
            (p, agent_name, action_logs_dir, args.input_dir, not args.no_artifacts,
             args.normalization)
            for p in instance_paths
        ]

        def _progress(iterable, total):
            if not args.no_tqdm:
                return tqdm(iterable, total=total, desc=agent_name)
            import time
            step = max(1, total // 100)  # ~every 1% instead of every 10%
            start = time.monotonic()
            def _gen():
                for i, item in enumerate(iterable, 1):
                    yield item
                    if i % step == 0 or i == total:
                        elapsed = time.monotonic() - start
                        rate = i / elapsed if elapsed > 0 else 0.0
                        eta = (total - i) / rate if rate > 0 else float('inf')
                        print(
                            f"  [{agent_name}] {i}/{total}  "
                            f"({rate:.2f} inst/s, elapsed {elapsed:.0f}s, ETA {eta:.0f}s)",
                            flush=True,
                        )
            return _gen()

        # Sequential (workers=1): prime _WORKER_MODEL in main process for Agent
        if args.workers <= 1:
            if agent_name.startswith('Agent'):
                _worker_init(args.weights, args.hidden_dim, args.num_layers, device)
            for task in _progress(tasks, len(tasks)):
                try:
                    inst_name, result = _eval_one(task)
                    database[inst_name][agent_name] = result
                except Exception as e:
                    print(f"  Error evaluating {os.path.basename(task[0])}: {e}")

        # Parallel: each worker loads the model once via initializer
        else:
            init_fn   = _worker_init if agent_name.startswith('Agent') else None
            init_args = (args.weights, args.hidden_dim, args.num_layers, device) if agent_name.startswith('Agent') else ()
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=init_fn,
                initargs=init_args,
                mp_context=multiprocessing.get_context('spawn'),
            ) as pool:
                futures = {pool.submit(_eval_one, t): t for t in tasks}
                for fut in _progress(as_completed(futures), len(tasks)):
                    try:
                        inst_name, result = fut.result()
                        database[inst_name][agent_name] = result
                    except Exception as e:
                        failed = os.path.basename(futures[fut][0])
                        print(f"  Error evaluating {failed}: {e}")
    
    print(f"\n{'='*60}")
    print("Saving results...")
    print(f"{'='*60}\n")

    # Build column list dynamically: fixed heuristics + optional solvers + Agent_{norm}
    base_cols    = ['FCFS', 'SPT', 'Priority', 'WTSP']
    solver_cols  = [name for name, _ in solver_sources if any(name in database[i] for i in database)]
    all_cols     = base_cols + solver_cols + [agent_col_name]

    # Only keep columns that actually have data in this run
    present_cols = [c for c in all_cols if any(c in database[i] for i in database)]

    new_df = pd.DataFrame.from_dict(database, orient='index')

    if args.output_csv:
        # ── Shard mode ──────────────────────────────────────────────────────
        # Used for parallel/cluster runs: each (seed, normalization) combination
        # writes to its own file instead of read-modify-writing the shared CSV,
        # which would race when many Slurm array tasks run at the same time.
        # Only the newly-computed agent column is kept (heuristic columns, if
        # reused via --agent-only, already live in the shared CSV untouched).
        shard_cols = [agent_col_name] if args.agent_only else present_cols
        shard_df   = new_df.reindex(columns=shard_cols)

        out_dir = os.path.dirname(args.output_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        tmp_path = f"{args.output_csv}.tmp{os.getpid()}"
        shard_df.to_csv(tmp_path)
        os.replace(tmp_path, args.output_csv)   # atomic rename on POSIX

        print(f"Shard results saved to: {args.output_csv}")
        print(f"Agent column:            {agent_col_name}")
    else:
        # ── Merge mode ──────────────────────────────────────────────────────
        # Single-process fallback (local/manual runs). An advisory file lock
        # guards the read-modify-write against another concurrent invocation.
        import fcntl
        new_df = new_df.reindex(columns=present_cols)
        lock_path = csv_path + '.lock'
        with open(lock_path, 'w') as lockfile:
            fcntl.flock(lockfile, fcntl.LOCK_EX)
            try:
                # Merge with existing CSV so previous Agent_* columns are never lost.
                # existing_df.update(new_df) overwrites shared cells; columns/rows only
                # present in the existing CSV are left untouched.
                if os.path.exists(csv_path):
                    existing_df = pd.read_csv(csv_path, index_col=0)
                    existing_df.update(new_df)                               # overwrite shared (row, col) cells
                    for col in new_df.columns:                               # add new columns not yet in CSV
                        if col not in existing_df.columns:
                            existing_df[col] = new_df[col]
                    new_rows = new_df.index.difference(existing_df.index)
                    if len(new_rows) > 0:                                    # add new instance rows if any
                        existing_df = pd.concat([existing_df, new_df.loc[new_rows]])
                    merged_df = existing_df
                else:
                    merged_df = new_df

                merged_df['instance_num'] = (
                    merged_df.index
                             .to_series()
                             .str.extract(r'(\d+)')[0]
                             .astype(int)
                )
                merged_df = merged_df.sort_values('instance_num').drop(columns='instance_num')

                tmp_path = f"{csv_path}.tmp{os.getpid()}"
                merged_df.to_csv(tmp_path)
                os.replace(tmp_path, csv_path)   # atomic rename on POSIX
            finally:
                fcntl.flock(lockfile, fcntl.LOCK_UN)

        print(f"Results saved to: {csv_path}")
        print(f"Agent column:     {agent_col_name}")

    print(f"Columns in this run: {', '.join(present_cols)}")
    if not args.no_artifacts:
        print(f"Gantt charts saved to: {args.input_dir}/ directory")
        print(f"\nAction logs saved to: {action_logs_dir}/")
