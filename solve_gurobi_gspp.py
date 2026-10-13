#!/usr/bin/env python3
"""
Solve a BAP instance with Gurobi using the Generalized Set Partitioning
Problem (GSPP) formulation (Christensen & Holst, 2008; Buhrkal et al., 2011),
as an alternative to the sequencing/big-M model of solve_gurobi.py.

Columns are (vessel v, berth b, start time t) triples with integer t; column
cost p_v * (t + h_vb - a_v). Constraints:
    sum_{b,t} x_vbt = 1                                  for every vessel v
    sum_{v, t <= tau < t + h_vb} x_vbt <= 1              for every berth b, time tau

Only compatible (v, b) pairs get columns. The start-time window of each column
is [a_v, t_max] with
    t_max = min(a_v + floor((UB - LB) / p_v),  deadline_v - h_vb,  closing_b - h_vb)
where UB is the cost of the best dispatching-rule solution and LB the lower
bound sum_v p_v min_b h_vb. The first term is valid for every solution with cost
<= UB: its cost is at least p_v * w_v + LB, so its waiting w_v <= (UB - LB) / p_v.
The best dispatching-rule solution is passed to Gurobi as a MIP start.

Reads our .txt instances and DBAP benchmark instances (Kramer, Lalla-Ruiz, Iori
& Voss format; see BAPInstance.from_dbap_file). Writes one JSON per instance
with status, objective, best bound, gap, model size, timings and the schedule,
which is checked for feasibility independently of the model.

Usage:
    python solve_gurobi_gspp.py --instance-file data/instances/validation/instance_1_10v3b_C05_r1.txt \\
        --timeout 1800 --result-dir results/validation/gspp
    python solve_gurobi_gspp.py --instance-file data/benchmark/f200x15-01.txt \\
        --format dbap --result-dir results/benchmark/gspp
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import gurobipy as gp
from gurobipy import GRB

from BAPInstance import BAPInstance, from_dbap_file, lower_bound
from BAPEnvironment import BAPEnvironment
from evaluate_all import FCFSAgent, SPTAgent, PriorityAgent, WTSPAgent


def load_instance(path: Path, fmt: str) -> BAPInstance:
    if fmt == "auto":
        first = [l for l in path.read_text().splitlines() if l.strip()][:2]
        fmt = "dbap" if len(first) == 2 and len(first[1].split()) == 1 else "bap"
    if fmt == "dbap":
        return from_dbap_file(str(path))
    instance = BAPInstance.from_file(str(path))
    instance.objective_offset = 0
    instance.deadlines = None
    instance.berth_closing = None
    return instance


def best_heuristic_schedule(instance):
    """Best FEASIBLE dispatching-rule solution: (cost, name, {vessel id: (berth, start)}),
    or (None, None, None) if no rule respects every deadline / berth closing time."""
    best = (None, None, None)
    for cls in (FCFSAgent, SPTAgent, PriorityAgent, WTSPAgent):
        env = BAPEnvironment(normalization="lower_bound")
        env.reset(instance)
        cls(env).solve()
        schedule = {v.id: (v.berth_assigned, v.start_time)
                    for v in env.scheduled_finished + env.scheduled_processing}
        if check_schedule(instance, schedule):
            continue
        cost = float(sum(env.objective_function))
        if best[0] is None or cost < best[0]:
            best = (cost, cls.__name__.replace("Agent", ""), schedule)
    return best


def column_blocks(instance, ub, lb):
    """Start-time window [t_lo, t_hi] of every compatible (vessel, berth) pair."""
    n, m = instance.num_vessels, instance.num_berths
    a = instance.arrival_times
    p = instance.priorities
    H = instance.handling_times
    blocks = []                       # (v, b, first t, last t)
    horizon_cap = max(a) + sum(max(h for h, ok in zip(H[v], instance.compatible[v]) if ok) for v in range(n))
    for v in range(n):
        # no feasible heuristic solution -> no UB-based window (deadlines/closing still apply)
        wait_max = int(np.floor((ub - lb) / p[v] + 1e-9)) if ub is not None else horizon_cap
        for b in range(m):
            if not instance.compatible[v][b]:
                continue
            t_max = a[v] + wait_max
            if instance.deadlines is not None:
                t_max = min(t_max, instance.deadlines[v] - H[v][b])
            if instance.berth_closing is not None:
                t_max = min(t_max, instance.berth_closing[b] - H[v][b])
            if t_max >= a[v]:
                blocks.append((v, b, a[v], t_max))
    return blocks


def model_size(instance, blocks):
    """(columns, rows, nonzeros) of the GSPP built from `blocks`."""
    H = instance.handling_times
    t0 = min(blk[2] for blk in blocks)
    t_end = max(blk[3] + H[blk[0]][blk[1]] for blk in blocks)
    ncols = sum(blk[3] - blk[2] + 1 for blk in blocks)
    nnz = sum((blk[3] - blk[2] + 1) * (1 + H[blk[0]][blk[1]]) for blk in blocks)
    return ncols, instance.num_vessels + instance.num_berths * (t_end - t0), nnz


def build_model(instance, blocks):
    """Columns (v, b, t) and the constraint matrix of the GSPP."""
    n, m = instance.num_vessels, instance.num_berths
    a = instance.arrival_times
    p = instance.priorities
    H = instance.handling_times
    t0 = min(blk[2] for blk in blocks)
    t_end = max(blk[3] + H[blk[0]][blk[1]] for blk in blocks)
    span = t_end - t0
    ncols = sum(blk[3] - blk[2] + 1 for blk in blocks)
    nnz = sum((blk[3] - blk[2] + 1) * (1 + H[blk[0]][blk[1]]) for blk in blocks)

    indptr = np.empty(ncols + 1, dtype=np.int64)
    indices = np.empty(nnz, dtype=np.int32)
    cost = np.empty(ncols, dtype=np.float64)
    col_v = np.empty(ncols, dtype=np.int32)
    col_b = np.empty(ncols, dtype=np.int32)
    col_t = np.empty(ncols, dtype=np.int64)
    first_col = {}
    c = pos = 0
    indptr[0] = 0
    for v, b, t_lo, t_hi in blocks:
        h = H[v][b]
        ts = np.arange(t_lo, t_hi + 1)
        k = len(ts)
        first_col[(v, b)] = (c, t_lo)
        rows = np.empty((k, 1 + h), dtype=np.int32)
        rows[:, 0] = v                                                    # vessel row
        rows[:, 1:] = n + b * span + (ts - t0)[:, None] + np.arange(h)    # berth-time rows
        indices[pos:pos + k * (1 + h)] = rows.ravel()
        indptr[c + 1:c + k + 1] = pos + (1 + h) * np.arange(1, k + 1)
        cost[c:c + k] = p[v] * (ts + h - a[v])
        col_v[c:c + k], col_b[c:c + k], col_t[c:c + k] = v, b, ts
        c += k
        pos += k * (1 + h)
    A = sp.csc_matrix((np.ones(nnz), indices, indptr), shape=(n + m * span, ncols)).tocsr()
    return A, cost, col_v, col_b, col_t, first_col


def check_schedule(instance, schedule):
    """Independent feasibility check; returns a list of violations."""
    problems = []
    if sorted(schedule) != list(range(instance.num_vessels)):
        problems.append("not every vessel scheduled exactly once")
    spans = {}
    for v, (b, t) in schedule.items():
        h = instance.handling_times[v][b]
        if not instance.compatible[v][b]:
            problems.append(f"vessel {v} at incompatible berth {b}")
        if t < instance.arrival_times[v]:
            problems.append(f"vessel {v} starts before arrival")
        if instance.deadlines is not None and t + h > instance.deadlines[v]:
            problems.append(f"vessel {v} misses its deadline")
        if instance.berth_closing is not None and t + h > instance.berth_closing[b]:
            problems.append(f"vessel {v} ends after berth {b} closes")
        spans.setdefault(b, []).append((t, t + h))
    for b, s in spans.items():
        s.sort()
        if any(s2 < e1 for (_, e1), (s2, _) in zip(s, s[1:])):
            problems.append(f"overlap at berth {b}")
    return problems


def make_env():
    # uses the Gurobi license configured on the machine (gurobi.lic)
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--instance-file", type=Path, required=True)
    parser.add_argument("--format", choices=["auto", "bap", "dbap"], default="auto")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--result-dir", type=Path, default=Path("gurobi-gspp-results"))
    parser.add_argument("--max-nnz", type=float, default=150e6,
                        help="Do not build models with more non-zeros than this (they would not "
                             "fit in memory); the result is recorded as TOO_LARGE")
    args = parser.parse_args()

    t_start = time.time()
    instance = load_instance(args.instance_file, args.format)
    ub, ub_rule, ub_schedule = best_heuristic_schedule(instance)
    lb = float(lower_bound(instance))
    blocks = column_blocks(instance, ub, lb)
    ncols, nrows, nnz = model_size(instance, blocks)
    n = instance.num_vessels
    offset = instance.objective_offset
    print(f"{args.instance_file.name}: UB={ub if ub is None else round(ub)} ({ub_rule}) LB={lb:.0f} "
          f"columns={ncols:,} rows={nrows:,} nnz={nnz:,}", flush=True)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    out = args.result_dir / f"{args.instance_file.stem}_gspp.json"
    if nnz > args.max_nnz:
        out.write_text(json.dumps({
            "instance_file": str(args.instance_file), "instance_name": args.instance_file.name,
            "formulation": "GSPP", "status": "TOO_LARGE", "optimal": False,
            "elapsed_sec": time.time() - t_start, "num_vessels": n, "num_berths": instance.num_berths,
            "num_columns": ncols, "num_rows": nrows, "nnz": nnz, "max_nnz": args.max_nnz,
            "heuristic_ub": None if ub is None else ub + offset, "heuristic_ub_rule": ub_rule,
            "lower_bound": lb + offset, "objective_offset": offset,
        }, indent=2))
        print(f"  TOO_LARGE (nnz {nnz:,} > {args.max_nnz:,.0f}): model not built; saved {out}")
        return
    A, cost, col_v, col_b, col_t, first_col = build_model(instance, blocks)

    env = make_env()
    model = gp.Model("BAP_GSPP", env=env)
    model.setParam("TimeLimit", max(1.0, args.timeout - (time.time() - t_start)))
    model.setParam("MIPGap", 1e-4)
    model.setParam("Threads", args.threads)
    x = model.addMVar(A.shape[1], vtype=GRB.BINARY, obj=cost, name="x")
    sense = np.full(A.shape[0], GRB.LESS_EQUAL)
    sense[:n] = GRB.EQUAL
    model.addMConstr(A, x, sense, np.ones(A.shape[0]))
    model.ModelSense = GRB.MINIMIZE

    if ub_schedule is not None:
        start = np.zeros(A.shape[1])
        for v, (b, t) in ub_schedule.items():
            c0, t_lo = first_col[(v, b)]
            start[c0 + (t - t_lo)] = 1.0
        x.Start = start
    build_time = time.time() - t_start

    model.optimize()
    elapsed = time.time() - t_start

    status = {GRB.OPTIMAL: "OPTIMAL", GRB.TIME_LIMIT: "TIME_LIMIT"}.get(model.Status, str(model.Status))
    result = {
        "instance_file": str(args.instance_file),
        "instance_name": args.instance_file.name,
        "formulation": "GSPP",
        "status": status,
        "optimal": model.Status == GRB.OPTIMAL,
        "elapsed_sec": elapsed,
        "build_sec": build_time,
        "num_vessels": n,
        "num_berths": instance.num_berths,
        "num_columns": int(A.shape[1]),
        "num_rows": int(A.shape[0]),
        "nnz": int(A.nnz),
        "heuristic_ub": None if ub is None else ub + offset,
        "heuristic_ub_rule": ub_rule,
        "lower_bound": lb + offset,
        "objective_offset": offset,
    }
    if model.SolCount > 0:
        chosen = np.flatnonzero(x.X > 0.5)
        schedule = {int(col_v[c]): (int(col_b[c]), int(col_t[c])) for c in chosen}
        a, p, H = instance.arrival_times, instance.priorities, instance.handling_times
        waiting = float(sum(p[v] * (t - a[v]) for v, (b, t) in schedule.items()))
        handling = float(sum(p[v] * H[v][b] for v, (b, t) in schedule.items()))
        violations = check_schedule(instance, schedule)
        result.update({
            "objective": waiting + handling + offset,
            "best_bound": model.ObjBound + offset,
            "mip_gap": model.MIPGap,
            "waiting": waiting + offset,
            "handling": handling,
            "score": (waiting + handling + offset) / n,
            "gurobi_value": f"[({waiting + offset}, {handling}), {(waiting + handling + offset) / n}]"
                            + ("" if model.Status == GRB.OPTIMAL else "*"),
            "feasible": not violations,
            "violations": violations[:5],
            "schedule": [{"vessel": (instance.original_ids[v] if hasattr(instance, "original_ids") else v),
                          "berth": b, "start": t} for v, (b, t) in sorted(schedule.items())],
        })
        print(f"  {status} in {elapsed:.1f}s: objective={result['objective']:.0f} "
              f"bound={result['best_bound']:.0f} gap={model.MIPGap:.2%} feasible={not violations}", flush=True)
    else:
        print(f"  {status} in {elapsed:.1f}s: no solution", flush=True)

    out.write_text(json.dumps(result, indent=2))
    print(f"  saved {out}")


if __name__ == "__main__":
    main()
