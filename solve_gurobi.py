#!/usr/bin/env python3
"""
Solve BAP instances with Gurobi using the sequencing (big-M) formulation of
the paper (Section 3):
  - binary assignment  x[v, b]
  - integer start time t[v] >= a[v]
  - binary ordering    y[v, v'] (v served immediately before v' at the same berth)
  - objective: min sum_v p_v * (t[v] + sum_b h[v,b] * x[v,b] - a[v])

Single-instance mode (used for the paper) writes one JSON per instance with the
status, objective, bound, solve time and schedule:
    python solve_gurobi.py --instance-file data/instances/test/instance_1_80v5b_C05_r1.txt \\
        --timeout 1800 --result-dir results/test/gurobi
    python solve_gurobi.py --instance-file data/benchmark/f200x15-01.txt --format dbap \\
        --timeout 1800 --result-dir results/benchmark/gurobi

Folder mode solves every .txt instance of --input-dir and appends the results to
the heuristic_results_*.csv of that folder (see evaluate_all.py).
Gurobi uses the license configured on the machine (gurobi.lic).
"""

import argparse
import csv
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gurobipy as gp
from gurobipy import GRB

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCRIPT_DIR         = Path(__file__).parent
TIMEOUT_SEC        = 1800          # 30 minutes per instance
CONGESTION_FOLDERS = ["data/instances/test"]

# ---------------------------------------------------------------------------
# Graceful interrupt handling
# ---------------------------------------------------------------------------
_INTERRUPTED = False

def _handle_signal(signum, frame):
    global _INTERRUPTED
    if not _INTERRUPTED:
        print("\n\n  [INTERRUPTED] Caught signal — stopping after current instance...", flush=True)
    _INTERRUPTED = True

signal.signal(signal.SIGINT,  _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# ---------------------------------------------------------------------------
# Instance reader  (.txt format)
# ---------------------------------------------------------------------------
def read_instance_txt(txt_path: Path) -> dict:
    """
    Parse a BAP instance .txt file.

    Format:
        Line 0  : V  (number of vessels)
        Lines 1..V : <id> <arrival> <0> [h1,h2,...,hB] <priority> <0>
        Line V+1: B  (number of berths)

    Returns dict with keys: V, B, arrival, handling (V×B flat row-major), priority, bigM
    """
    lines = [ln.strip() for ln in txt_path.read_text().splitlines() if ln.strip()]
    V = int(lines[0])

    arrival  = []
    priority = []
    handling_rows = []

    for i in range(1, V + 1):
        parts = lines[i].split()
        # parts: id, arrival, 0, [h1,h2,...,hB], priority, 0
        arrival.append(int(parts[1]))
        priority.append(int(parts[-2]))
        # Extract the list inside [...]
        ht_str = re.search(r"\[([^\]]+)\]", lines[i]).group(1)
        handling_rows.append([int(x) for x in ht_str.split(",")])

    B = int(lines[V + 1])

    # Flatten handling times row-major: index v*B + b
    handling_flat = [handling_rows[v][b] for v in range(V) for b in range(B)]

    # Big-M = max end time possible = max_arrival + max_handling_time
    big_M = max(arrival) + max(handling_flat) * V + 1

    return {
        "V": V,
        "B": B,
        "arrival":  arrival,
        "priority": priority,
        "handling": handling_flat,   # V*B, row-major
        "bigM":     big_M,
    }


def read_instance_dbap(path: Path) -> dict:
    """
    DBAP benchmark instance (Kramer, Lalla-Ruiz, Iori & Voss format) as the same
    dict as read_instance_txt, plus berth compatibility, vessel deadlines and
    berth closing times. Vessels are sorted by arrival and arrivals before the
    common berth opening time are moved to it (BAPInstance.from_dbap_file); the
    removed waiting is returned as `objective_offset`.
    """
    from BAPInstance import from_dbap_file
    inst = from_dbap_file(str(path))
    V, B = inst.num_vessels, inst.num_berths
    handling_flat = [inst.handling_times[v][b] for v in range(V) for b in range(B)]
    compatible_flat = [inst.compatible[v][b] for v in range(V) for b in range(B)]
    max_h = max(h for h, ok in zip(handling_flat, compatible_flat) if ok)
    return {
        "V": V,
        "B": B,
        "arrival":  list(inst.arrival_times),
        "priority": list(inst.priorities),
        "handling": handling_flat,
        "compatible": compatible_flat,
        "deadline": list(inst.deadlines),
        "berth_closing": list(inst.berth_closing),
        "objective_offset": inst.objective_offset,
        "bigM": max(inst.arrival_times) + max_h * V + 1,
    }


# ---------------------------------------------------------------------------
# MIP model builder and solver
# ---------------------------------------------------------------------------
def solve_instance(inst: dict, timeout_sec: int) -> dict:
    """
    Formulate and solve the Discrete BAP as a MIP with Gurobi.

    Returns a dict with:
        status      : "OPTIMAL" | "SUBOPTIMAL" | "INFEASIBLE" | "UNKNOWN" | "ERROR"
        waiting     : float or None   (priority-weighted total waiting)
        handling    : float or None   (priority-weighted total handling)
        num_vessels : int
        elapsed     : float
        solution_data : dict or None
    """
    V  = inst["V"]
    B  = inst["B"]
    a  = inst["arrival"]
    p  = inst["priority"]
    h  = inst["handling"]   # h[v*B + b]
    M  = inst["bigM"]

    def H(v, b):
        return h[v * B + b]

    t0 = time.time()
    result = {
        "status":        "UNKNOWN",
        "waiting":       None,
        "handling":      None,
        "num_vessels":   V,
        "elapsed":       0.0,
        "solution_data": None,
    }

    try:
        # uses the Gurobi license configured on the machine (gurobi.lic)
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)          # silence solver output
        env.start()

        model = gp.Model("BAP", env=env)
        model.setParam("TimeLimit", timeout_sec)
        model.setParam("MIPGap", 1e-4)

        # Abort the solve immediately if Ctrl+C was pressed
        def _interrupt_callback(model, where):
            if _INTERRUPTED:
                model.terminate()
        model.setParam("LogToConsole", 0)
        # ── Decision variables — mirror BAPModel.mzn exactly ─────────────
        # t[v]      : start time of vessel v  (integer, ≥ 0)
        t = model.addVars(V, vtype=GRB.INTEGER, lb=0, name="t")

        # x[v,b]    : 1 if vessel v assigned to berth b
        x = model.addVars(V, B, vtype=GRB.BINARY, name="x")

        # y[v,v2]   : 1 if v precedes v2 at the same berth  (full V×V, v≠v2)
        y = model.addVars(V, V, vtype=GRB.BINARY, name="y")

        # f[v]      : 1 if v is the first vessel served at its berth
        f = model.addVars(V, vtype=GRB.BINARY, name="f")

        # l[v]      : 1 if v is the last  vessel served at its berth
        l = model.addVars(V, vtype=GRB.BINARY, name="l")

        # ── Benchmark (DBAP) extensions: incompatible pairs, deadlines, berth closing ──
        if inst.get("compatible") is not None:
            for v in range(V):
                for b in range(B):
                    if not inst["compatible"][v * B + b]:
                        x[v, b].ub = 0
        if inst.get("deadline") is not None:
            for v in range(V):
                model.addConstr(
                    t[v] + gp.quicksum(H(v, b) * x[v, b] for b in range(B)) <= inst["deadline"][v],
                    name=f"deadline_{v}")
        if inst.get("berth_closing") is not None:
            for v in range(V):
                for b in range(B):
                    if inst.get("compatible") is None or inst["compatible"][v * B + b]:
                        model.addConstr(
                            t[v] + H(v, b) <= inst["berth_closing"][b] + M * (1 - x[v, b]),
                            name=f"closing_{v}_{b}")

        # ── Arrival constraint ─────────────────────────────────────────────
        # arrival_time[v] <= t[v]
        for v in range(V):
            model.addConstr(t[v] >= a[v], name=f"arrival_{v}")

        # ── Each vessel assigned to exactly one berth ──────────────────────
        # sum_b x[v,b] = 1
        for v in range(V):
            model.addConstr(
                gp.quicksum(x[v, b] for b in range(B)) == 1,
                name=f"assign_{v}"
            )

        # ── f / l definitions ─────────────────────────────────────────────
        # f[v] + sum_{v2 ≠ v} y[v2,v] = 1   (exactly one predecessor, or first)
        # l[v] + sum_{v2 ≠ v} y[v,v2] = 1   (exactly one successor,   or last)
        for v in range(V):
            model.addConstr(
                f[v] + gp.quicksum(y[v2, v] for v2 in range(V) if v2 != v) == 1,
                name=f"first_{v}"
            )
            model.addConstr(
                l[v] + gp.quicksum(y[v, v2] for v2 in range(V) if v2 != v) == 1,
                name=f"last_{v}"
            )

        # ── f/l consistency across berths ─────────────────────────────────
        # f[v]+f[v2] <= 3 - x[v,b] - x[v2,b]  for all b, v≠v2
        #   → at most one "first" per berth
        # l[v]+l[v2] <= 3 - x[v,b] - x[v2,b]  for all b, v≠v2
        #   → at most one "last"  per berth
        for b in range(B):
            for v in range(V):
                for v2 in range(V):
                    if v == v2:
                        continue
                    model.addConstr(
                        f[v] + f[v2] <= 3 - x[v, b] - x[v2, b],
                        name=f"one_first_{b}_{v}_{v2}"
                    )
                    model.addConstr(
                        l[v] + l[v2] <= 3 - x[v, b] - x[v2, b],
                        name=f"one_last_{b}_{v}_{v2}"
                    )

        # ── y same-berth consistency ───────────────────────────────────────
        # y[v,v2]=1 only if both vessels are at the same berth:
        #   y[v,v2] - 1 <= x[v,b] - x[v2,b]   ↔  y[v,v2] <= x[v,b] - x[v2,b] + 1
        #   x[v,b] - x[v2,b] <= 1 - y[v,v2]   ↔  x[v,b] - x[v2,b] + y[v,v2] <= 1
        for b in range(B):
            for v in range(V):
                for v2 in range(V):
                    if v == v2:
                        continue
                    model.addConstr(
                        y[v, v2] - 1 <= x[v, b] - x[v2, b],
                        name=f"ysame1_{b}_{v}_{v2}"
                    )
                    model.addConstr(
                        x[v, b] - x[v2, b] <= 1 - y[v, v2],
                        name=f"ysame2_{b}_{v}_{v2}"
                    )

        # ── No-overlap (precedence) ────────────────────────────────────────
        # t[v] + Σ_b h[v,b]*x[v,b] - M*(1-y[v,v2]) <= t[v2]   for all v≠v2
        for v in range(V):
            for v2 in range(V):
                if v == v2:
                    continue
                model.addConstr(
                    t[v]
                    + gp.quicksum(H(v, b) * x[v, b] for b in range(B))
                    - M * (1 - y[v, v2])
                    <= t[v2],
                    name=f"prec_{v}_{v2}"
                )

        # ── Objective: min Σ_v p_v * (t[v] + Σ_b h[v,b]*x[v,b] - a[v]) ──
        obj = gp.quicksum(
            p[v] * (t[v] + gp.quicksum(H(v, b) * x[v, b] for b in range(B)) - a[v])
            for v in range(V)
        )
        model.setObjective(obj, GRB.MINIMIZE)

        model.optimize()

        elapsed = time.time() - t0
        result["elapsed"] = elapsed

        status = model.Status
        has_solution = model.SolCount > 0

        if not has_solution:
            if status == GRB.INFEASIBLE:
                result["status"] = "INFEASIBLE"
            else:
                result["status"] = "UNKNOWN"
            return result

        # Extract solution
        t_vals = [int(round(t[v].X)) for v in range(V)]
        x_vals = [[int(round(x[v, b].X)) for b in range(B)] for v in range(V)]

        # Compute weighted waiting and handling
        total_wt = sum((t_vals[v] - a[v]) * p[v] for v in range(V))
        total_ht = sum(
            H(v, b) * x_vals[v][b] * p[v]
            for v in range(V) for b in range(B)
        )

        result["waiting"]  = float(total_wt)
        result["handling"] = float(total_ht)

        if status == GRB.OPTIMAL:
            result["status"] = "OPTIMAL"
        else:
            result["status"] = "SUBOPTIMAL"

        result["solution_data"] = {
            "t_vals":        t_vals,
            "x_vals":        x_vals,
            "arrival_times": a,
            "priorities":    p,
            "handling_times": h,
            "num_vessels":   V,
            "num_berths":    B,
        }

    except Exception as exc:
        import traceback
        result["elapsed"] = time.time() - t0
        result["status"]  = "ERROR"
        print(f"    [ERROR] {exc}")
        traceback.print_exc()

    return result


# ---------------------------------------------------------------------------
# Gantt chart
# ---------------------------------------------------------------------------
def save_gantt_gurobi(solution_data: dict, instance_stem: str,
                      folder_path: Path, optimal: bool):
    """Save a Gantt chart PNG to <folder_path>/Gurobi/<instance_stem>.png"""
    t_vals  = solution_data["t_vals"]
    x_vals  = solution_data["x_vals"]
    a       = solution_data["arrival_times"]
    p       = solution_data["priorities"]
    h_flat  = solution_data["handling_times"]
    V       = solution_data["num_vessels"]
    B       = solution_data["num_berths"]

    def H(v, b):
        return h_flat[v * B + b]

    assignments = []
    wt_weighted = 0.0
    ht_weighted = 0.0
    for v in range(V):
        berth = next((b for b in range(B) if x_vals[v][b] == 1), None)
        if berth is None:
            continue
        ht_v = H(v, berth)
        assignments.append((v, berth, t_vals[v], ht_v))
        wt_weighted += (t_vals[v] - a[v]) * p[v]
        ht_weighted += ht_v * p[v]

    objective = wt_weighted + ht_weighted
    score = objective / V

    colors = plt.cm.Set3.colors

    fig, ax = plt.subplots(figsize=(15, 8))

    for (v, berth, start, ht) in assignments:
        color = colors[v % len(colors)]
        ax.barh(berth, ht, left=start, height=0.6,
                color=color, alpha=0.8, edgecolor="black", linewidth=1)
        ax.text(start + ht / 2, berth, f"V{v + 1}",
                ha="center", va="center", fontsize=9, fontweight="bold")

    ax.set_yticks(range(B))
    ax.set_yticklabels([f"Berth {b + 1}" for b in range(B)])
    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel("Berth", fontsize=12)

    status_label = "OPTIMAL" if optimal else "SUBOPTIMAL*"
    agent_label  = f"Gurobi ({status_label})"
    title  = f"{agent_label} - {instance_stem}\n"
    title += f"Objective: {objective:.2f} (Waiting: {wt_weighted:.2f}, Handling: {ht_weighted:.2f})\n"
    title += f"Normalized: {score:.2f}"
    ax.set_title(title, fontsize=14, fontweight="bold")

    ax.grid(axis="x", linestyle="--", alpha=0.3)
    plt.tight_layout()

    out_dir = folder_path / "Gurobi"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{instance_stem}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Gantt saved → {out_path.relative_to(folder_path.parent)}")


# ---------------------------------------------------------------------------
# Action log (JSON)
# ---------------------------------------------------------------------------
def save_action_log_gurobi(solution_data: dict, instance_stem: str,
                           folder_path: Path, optimal: bool):
    """Save action log JSON to <folder_path>/action_logs/Gurobi/<stem>_actions.json"""
    t_vals  = solution_data["t_vals"]
    x_vals  = solution_data["x_vals"]
    a       = solution_data["arrival_times"]
    p       = solution_data["priorities"]
    h_flat  = solution_data["handling_times"]
    V       = solution_data["num_vessels"]
    B       = solution_data["num_berths"]

    def H(v, b):
        return h_flat[v * B + b]

    entries = []
    for v in range(V):
        berth = next((b for b in range(B) if x_vals[v][b] == 1), None)
        if berth is None:
            continue
        ht_v  = H(v, berth)
        start = t_vals[v]
        end   = start + ht_v
        wt    = start - a[v]
        entries.append({
            "vessel_id":           v,
            "berth_id":            berth,
            "vessel_arrival_time": a[v],
            "vessel_priority":     p[v],
            "handling_time":       ht_v,
            "vessel_start_time":   start,
            "vessel_end_time":     end,
            "vessel_waiting_time": wt,
            "optimal":             optimal,
        })

    entries.sort(key=lambda e: (e["vessel_start_time"], e["vessel_id"]))
    for step, entry in enumerate(entries):
        entry["step"] = step

    out_dir = folder_path / "action_logs" / "Gurobi"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{instance_stem}_actions.json"
    with open(out_path, "w") as f:
        json.dump(entries, f, indent=2)
    print(f"  Action log saved → {out_path.relative_to(folder_path.parent)}")


# ---------------------------------------------------------------------------
# CSV helpers  (identical logic to solve_ortools.py)
# ---------------------------------------------------------------------------
def load_csv(csv_path: Path) -> tuple[list[str], dict[str, dict]]:
    rows = {}
    fieldnames = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        for row in reader:
            key = row[fieldnames[0]]
            rows[key] = dict(row)
    return fieldnames, rows


def save_csv(csv_path: Path, fieldnames: list[str], rows: dict[str, dict]):
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows.values():
            writer.writerow(row)


def format_result(waiting: float, handling: float, num_vessels: int, optimal: bool) -> str:
    score  = (waiting + handling) / num_vessels
    marker = "" if optimal else "*"
    return f"[({waiting}, {handling}), {round(score, 10)}]{marker}"


def solve_single_instance_to_file(instance_file: Path, timeout_sec: int,
                                  output_dir: Path | None = None,
                                  save_action_log: bool = True,
                                  save_gantt: bool = False,
                                  instance_format: str = "bap"):
    """Solve one .txt instance and save a standalone JSON result file (no CSV writes)."""
    if not instance_file.exists():
        raise FileNotFoundError(f"Instance file not found: {instance_file}")

    if instance_file.suffix != ".txt":
        raise ValueError(f"Expected a .txt instance file, got: {instance_file}")

    folder_path = instance_file.parent
    instance_stem = instance_file.stem

    print(f"\n  Solving {instance_file.name} ... (timeout {timeout_sec}s)")
    inst = read_instance_dbap(instance_file) if instance_format == "dbap" else read_instance_txt(instance_file)
    res = solve_instance(inst, timeout_sec)
    # DBAP: add back the constant waiting removed by moving early arrivals to the berth opening time
    if res["waiting"] is not None and inst.get("objective_offset"):
        res["waiting"] += inst["objective_offset"]
    elapsed_str = f"{res['elapsed']:.1f}s"

    if output_dir is None:
        out_dir = folder_path / "gurobi_single_results"
    else:
        out_dir = output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{instance_stem}_gurobi.json"

    payload = {
        "instance_file": str(instance_file),
        "instance_name": instance_file.name,
        "status": res["status"],
        "elapsed_sec": res["elapsed"],
        "num_vessels": res["num_vessels"],
        "waiting": res["waiting"],
        "handling": res["handling"],
        "score": None,
        "gurobi_value": "-",
        "optimal": False,
    }

    if res["status"] in ("OPTIMAL", "SUBOPTIMAL"):
        optimal = res["status"] == "OPTIMAL"
        value = format_result(res["waiting"], res["handling"], res["num_vessels"], optimal)
        score = (res["waiting"] + res["handling"]) / res["num_vessels"]
        payload["score"] = score
        payload["gurobi_value"] = value
        payload["optimal"] = optimal

        print(f"  [{instance_file.name}] {res['status']} in {elapsed_str}  →  {value}")

        sol_data = res.get("solution_data")
        if sol_data:
            if save_gantt:
                try:
                    save_gantt_gurobi(sol_data, instance_stem, folder_path, optimal)
                except Exception as exc:
                    print(f"  [WARN] Gantt failed: {exc}")
            if save_action_log:
                try:
                    save_action_log_gurobi(sol_data, instance_stem, folder_path, optimal)
                except Exception as exc:
                    print(f"  [WARN] Action log failed: {exc}")
    else:
        print(f"  [{instance_file.name}] {res['status']} in {elapsed_str}  →  -")

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  Instance result saved → {out_path}")


# ---------------------------------------------------------------------------
# Folder processor
# ---------------------------------------------------------------------------
def get_folder_config(folder: str):
    base      = SCRIPT_DIR / folder
    csv_files = sorted(base.glob("heuristic_results_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV found in {base}")
    txt_files = sorted(base.glob("instance_*.txt"))
    return base, csv_files[0], txt_files


def process_folder(folder: str, timeout_sec: int,
                   force: bool = False, only_instance: str = None):
    print(f"\n{'='*70}")
    print(f"  Folder: {folder}")
    print(f"{'='*70}")

    folder_path, csv_path, txt_files = get_folder_config(folder)
    fieldnames, rows = load_csv(csv_path)

    # Add 'gurobi' column if missing
    if "gurobi" not in fieldnames:
        fieldnames.append("gurobi")

    if not txt_files:
        print(f"  No .txt instance files found in {folder_path}")
        return

    for txt_path in txt_files:
        instance_key = txt_path.name        # e.g. instance_1_10v5b.txt
        instance_stem = txt_path.stem       # e.g. instance_1_10v5b

        if only_instance and instance_stem != only_instance:
            continue

        # Find matching CSV row
        matched_key = None
        for k in rows:
            if Path(k).name == instance_key or k == instance_key:
                matched_key = k
                break

        if matched_key is None:
            print(f"  [WARN] No CSV row for {instance_key}, skipping.")
            continue

        current_val = rows[matched_key].get("gurobi", "")
        if not force and current_val and current_val != "-":
            print(f"  [{instance_key}] Already solved ({current_val}), skipping.")
            continue

        print(f"\n  Solving {instance_key} ... (timeout {timeout_sec}s)")
        inst = read_instance_txt(txt_path)
        res  = solve_instance(inst, timeout_sec)
        elapsed_str = f"{res['elapsed']:.1f}s"

        if res["status"] in ("OPTIMAL", "SUBOPTIMAL"):
            optimal = res["status"] == "OPTIMAL"
            label   = "OPTIMAL" if optimal else "SUBOPTIMAL"
            value   = format_result(
                res["waiting"], res["handling"], res["num_vessels"], optimal
            )
            print(f"  [{instance_key}] {label} in {elapsed_str}  →  {value}")

            sol_data = res.get("solution_data")
            if sol_data:
                try:
                    save_gantt_gurobi(sol_data, instance_stem, folder_path, optimal)
                except Exception as exc:
                    print(f"  [WARN] Gantt failed: {exc}")
                try:
                    save_action_log_gurobi(sol_data, instance_stem, folder_path, optimal)
                except Exception as exc:
                    print(f"  [WARN] Action log failed: {exc}")

        else:
            value = "-"
            print(f"  [{instance_key}] {res['status']} in {elapsed_str}  →  {value}")

        rows[matched_key]["gurobi"] = value
        save_csv(csv_path, fieldnames, rows)
        print(f"  CSV updated: {csv_path.name}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Solve BAP instances with Gurobi (pure MIP, no MiniZinc)."
    )
    parser.add_argument(
        "--input-dir", nargs="+",
        default=CONGESTION_FOLDERS,
        help="One or more directories containing .txt instance files and a heuristic_results_*.csv."
    )
    parser.add_argument(
        "--timeout", type=int, default=TIMEOUT_SEC,
        help=f"Solver time limit per instance in seconds (default: {TIMEOUT_SEC})."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-solve instances that already have a result in the CSV."
    )
    parser.add_argument(
        "--instance", type=str, default=None,
        help="Solve only this instance stem (e.g. instance_1_10v5b)."
    )
    parser.add_argument(
        "--instance-file", type=str, default=None,
        help="Solve exactly one instance by .txt path (CSV is not read/written)."
    )
    parser.add_argument(
        "--result-dir", type=str, default=None,
        help="Output directory for per-instance JSON when using --instance-file."
    )
    parser.add_argument(
        "--no-action-log", action="store_true",
        help="Disable per-vessel action log JSON export in single-instance mode."
    )
    parser.add_argument(
        "--save-gantt", action="store_true",
        help="Enable Gantt PNG export in single-instance mode."
    )
    parser.add_argument(
        "--format", choices=["bap", "dbap"], default="bap",
        help="Instance file format for --instance-file: our .txt format (default) or the DBAP benchmark format."
    )
    args = parser.parse_args()

    print("\nBAP Gurobi Solver (pure MIP)")
    print(f"  Timeout : {args.timeout}s ({args.timeout / 60:.0f} min) per instance")
    if args.instance_file:
        print(f"  Mode    : single-instance ({args.instance_file})")
    else:
        print(f"  Folders : {args.input_dir}")
    if args.force:
        print("  Mode    : FORCE (re-solving already solved instances)")

    # Verify Gurobi license
    try:
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        env.dispose()
        print(f"  Gurobi  : v{gp.gurobi.version()} ✓")
    except gp.GurobiError as e:
        print(f"  [ERROR] Gurobi license check failed: {e}")
        return

    if args.instance_file:
        try:
            solve_single_instance_to_file(
                instance_file=Path(args.instance_file).expanduser().resolve(),
                timeout_sec=args.timeout,
                output_dir=Path(args.result_dir).expanduser().resolve() if args.result_dir else None,
                save_action_log=not args.no_action_log,
                save_gantt=args.save_gantt,
                instance_format=args.format,
            )
        except (FileNotFoundError, ValueError) as e:
            print(f"  [ERROR] {e}")
            return
    else:
        for folder in args.input_dir:
            try:
                process_folder(folder, args.timeout,
                               force=args.force, only_instance=args.instance)
            except FileNotFoundError as e:
                print(f"  [ERROR] {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()
