"""Anticipatory decisions of the selected policy on the test set.

For every test instance, runs the selected policy (Ours) twice:
  - as trained, logging every deliberate skip (a skip taken while at least one
    assignment was available, i.e. inserted idle time);
  - with the skip action masked whenever an assignment is available (non-delay
    version of the same policy).
Writes one row per instance to results/anticipation/anticipation_test.csv. With
--uncertain-dir data/instances/uncertainty --out results/anticipation/anticipation_uncertainty.csv,
evaluates Ours (ETAs) and Known (actual arrivals), with and without skip, on the instances
with uncertain arrivals (Section 6.10).
"""
import argparse, os, sys, glob
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)

_MODEL = None


def _init(weights):
    import torch
    torch.set_num_threads(1)
    global _MODEL
    from agent import SingleGNNAgent
    m = SingleGNNAgent(vessel_features_dim=4, berth_features_dim=3, edge_features_dim=6,
                       hidden_dim=64, num_layers=3)
    ck = torch.load(weights, map_location='cpu')
    m.load_state_dict(ck.get('agent_state_dict') or ck.get('model_state_dict') or ck)
    m.eval()
    _MODEL = m


def _run(path, no_skip, env=None, inst=None):
    import types
    from BAPInstance import BAPInstance
    from BAPEnvironment import BAPEnvironment
    from agent import Agent
    if inst is None:
        inst = BAPInstance.from_file(path)
    if env is None:
        env = BAPEnvironment(instance_directory=None, generator=False, normalization='lower_bound')
    env.reset(inst)
    model = _MODEL
    stats = {'skips': 0, 'forced': 0, 'idle': 0.0, 'decisions': 0}
    orig = type(model).build_action_mask

    def mask_fn(self, graph_data, edge_logits, env, device=None):
        mask = orig(self, graph_data, edge_logits, env, device)
        any_assign = bool(mask[:-1].any())
        if no_skip and any_assign:
            mask[-1] = False
        stats['_any_assign'] = any_assign
        return mask

    model.build_action_mask = types.MethodType(mask_fn, model)
    try:
        agent = Agent(env, use_gnn=True)
        agent.model = model
        # wrap step to measure the idle berth time inserted by deliberate skips
        orig_step = env.step

        def step(action, *a, **k):
            stats['decisions'] += 1
            if action[0] == -1:
                if stats.get('_any_assign'):
                    stats['skips'] += 1
                    free = sum(1 for b in range(env.instance.num_berths) if env.vessel_to_berth[b] is None)
                    t0 = env.state.current_time
                    out = orig_step(action, *a, **k)
                    stats['idle'] += free * (env.state.current_time - t0)
                    return out
                stats['forced'] += 1
            return orig_step(action, *a, **k)

        env.step = step
        agent.solve(verbose=0, deterministic=True)
        obj = sum(env.objective_function)
    finally:
        del model.build_action_mask
    return obj, stats


def _wtsp(path):
    from BAPInstance import BAPInstance
    from BAPEnvironment import BAPEnvironment
    from evaluate_all import WTSPAgent
    env = BAPEnvironment(instance_directory=None, generator=False, normalization='lower_bound')
    env.reset(BAPInstance.from_file(path))
    WTSPAgent(env).solve(verbose=0, deterministic=True)
    return sum(env.objective_function)


def work(path):
    obj, st = _run(path, no_skip=False)
    obj_ns, st_ns = _run(path, no_skip=True)
    return dict(instance=os.path.basename(path), obj=obj, obj_noskip=obj_ns, obj_wtsp=_wtsp(path),
                skips=st['skips'], forced_skips=st['forced'], idle_inserted=st['idle'],
                decisions=st['decisions'], skips_noskip=st_ns['skips'])


def work_uncertain(task):
    """Ours (ETAs) and Known (actual arrivals), with and without skip, on one realisation."""
    inst_dir, name = task
    from BAPInstance import BAPInstance
    from BAPEnvironment import BAPEnvironment
    from evaluate_all import WTSPAgent
    from uncertainty import DISTRIBUTIONS, UncertainBAPEnvironment, load_realized_instance
    rows = []
    for dist in DISTRIBUTIONS:
        for beta in (1.0, 3.0, 10.0):
            path = os.path.join(inst_dir, dist, f"beta{beta:g}", name)
            mk = lambda: UncertainBAPEnvironment(normalization='lower_bound', distribution=dist, beta=beta)
            row = dict(instance=name, distribution=dist, beta=beta)
            for tag, no_skip in (('', False), ('_noskip', True)):
                obj, st = _run(path, no_skip, env=mk(), inst=load_realized_instance(path))
                row['obj' + tag] = obj
                if not no_skip:
                    row.update(skips=st['skips'], idle_inserted=st['idle'], decisions=st['decisions'])
                obj, st = _run(path, no_skip)          # known arrivals: realised file read as static
                row['obj_known' + tag] = obj
                if not no_skip:
                    row.update(skips_known=st['skips'], idle_known=st['idle'])
            env = mk(); env.reset(load_realized_instance(path))
            WTSPAgent(env).solve(verbose=0, deterministic=True)
            row['obj_wtsp'] = sum(env.objective_function)
            rows.append(row)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=os.path.join(ROOT, 'checkpoints/best_model.pth'))
    ap.add_argument('--instances', default=os.path.join(ROOT, 'data/instances/test'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results/anticipation/anticipation_test.csv'))
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--uncertain-dir', default=None)
    a = ap.parse_args()
    import pandas as pd
    if a.uncertain_dir:
        names = sorted(os.listdir(os.path.join(a.uncertain_dir, 'normal', 'beta1')))[:a.limit]
        with Pool(a.workers, initializer=_init, initargs=(a.weights,)) as p:
            rows = [r for rs in p.map(work_uncertain, [(a.uncertain_dir, n) for n in names], chunksize=2) for r in rs]
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print('wrote', a.out, len(rows))
        sys.exit()
    paths = sorted(glob.glob(os.path.join(a.instances, '*.txt')))[:a.limit]
    with Pool(a.workers, initializer=_init, initargs=(a.weights,)) as p:
        rows = p.map(work, paths, chunksize=4)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print('wrote', a.out, len(rows))
