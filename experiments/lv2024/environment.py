from BAPInstance import BAPInstance, lower_bound, wtsp_cost, fcfs_cost, spt_cost, priority_cost
import numpy as np
import torch

_NORM_FN = {
    'wtsp':     wtsp_cost,
    'fcfs':     fcfs_cost,
    'spt':      spt_cost,
    'priority': priority_cost,
}

ACTION_NUMBER = 5  # WFCFS, WECT, WEDD, SPTGI, GISPT (Table 2 of Lv et al., 2024)


def generate_instance_exponential(num_vessels, num_berths, seed=None, C=1.0,
                                  handling_time_range=(10, 200),
                                  priority_range=(1, 10)):
    """
    Generate a BAP instance with exponential arrival times.

    Matches the distributions used by the main repo's generator.py (same
    handling_time_range / priority_range, same exponential-arrival scheme via
    the congestion factor C) so Lv et al. instances are directly comparable
    to the GNN agent's training/test instances.

    Args:
        num_vessels: Number of vessels
        num_berths: Number of berths
        seed: Random seed for reproducibility
        C: Constant for lambda calculation (default 1.0) — negatively correlated
           with vessel congestion, matching Eq. (5-1) of Lv et al.
        handling_time_range: (min, max) for handling times
        priority_range: (min, max) for priority (service-weight) values

    Returns:
        str: Instance in JME text format
    """
    rng = np.random.default_rng(seed)

    handling_times = []
    total_handling_time = 0
    for v in range(num_vessels):
        vessel_times = []
        for b in range(num_berths):
            h_time = int(rng.integers(handling_time_range[0], handling_time_range[1] + 1))
            vessel_times.append(h_time)
            total_handling_time += h_time
        handling_times.append(vessel_times)

    # Mean inter-arrival = C * sum(handling_times) / (|B| * |V|**2), Eq. (5-1)
    I = C * total_handling_time / (num_berths * num_vessels * num_vessels)
    lambda_exp = 1.0 / I

    arrival_times = [0]
    for v in range(1, num_vessels):
        inter_arrival = rng.exponential(1.0 / lambda_exp)
        arrival_times.append(arrival_times[-1] + inter_arrival)
    arrival_times = [int(round(t)) for t in arrival_times]

    priorities = [int(rng.integers(priority_range[0], priority_range[1] + 1))
                  for _ in range(num_vessels)]

    lines = [str(num_vessels)]
    for v in range(num_vessels):
        vessel_id = v + 1
        handling_str = "[" + ", ".join(map(str, handling_times[v])) + "]"
        lines.append(f"{vessel_id} {arrival_times[v]} 0 {handling_str} {priorities[v]} 0")
    lines.append(str(num_berths))

    return "\n".join(lines) + "\n"


def generador(num_berths, vessel_sizes=(80, 100, 120), congestion_levels=(0.5, 1, 2), seed=None):
    """
    Endless stream of BAPInstances at a FIXED num_berths (the only size that
    determines the DQN's input dimension — see LvBAPEnvironment docstring),
    cycling deterministically through every (num_vessels, C) combination in
    `vessel_sizes` x `congestion_levels`, with a strictly-increasing seed so
    no instance is ever repeated. Mirrors the structure/conventions of
    BAPEnvironment.generador() in the main repo (same generate_instance_exponential,
    same never-repeat seeding), but yields one instance per call (DQN trains
    one episode per instance, unlike PPO's per-batch rollout) and varies
    num_vessels — which the GNN handles implicitly via its graph architecture,
    and which this MLP handles by cycling through explicitly since num_berths
    alone fixes its input size.

    Defaults (vessel_sizes=80/100/120, congestion_levels=0.5/1/2) match this
    repo's test-set vessel counts (generator.py --test-set) and the main
    repo's --generator training congestion range (BAPEnvironment.generador).
    """
    configuraciones = [(v, c) for v in vessel_sizes for c in congestion_levels]
    base = 0 if seed is None else int(seed)
    counter = 0
    while True:
        for num_vessels, c in configuraciones:
            counter += 1
            instance_seed = base * 1_000_003 + counter
            instance_txt = generate_instance_exponential(
                num_vessels=num_vessels, num_berths=num_berths, seed=instance_seed, C=c,
            )
            yield BAPInstance.from_txt(instance_txt)


class LvBAPEnvironment:
    """
    Interactive DQN environment implementing the Lv et al. (2024) dynamic berth
    allocation MDP, adapted to use the SAME objective as the rest of this repo
    (BAPInstance.objective_function: priority * (waiting_time + handling_time),
    the WTSP-style total weighted service cost) rather than the paper's plain
    weighted-waiting-time objective, and without discrete "vessel types" — this
    repo's instances carry a single continuous per-vessel priority, matching
    generator.py.

    The QNetwork's input dimension (state_dim) depends ONLY on num_berths —
    every state feature is either an aggregate over all vessels or indexed
    per-berth, never per-vessel — so num_vessels can (and does) vary freely
    across episodes of the same training run. One model is trained per
    num_berths value; instance vessel-count varies within that run via
    `generador` (see its docstring), matching how this repo's own
    BAPEnvironment.generador() varies instance parameters across episodes.

    Decision points occur exactly when >=1 arrived-but-unassigned vessel AND
    >=1 free berth exist simultaneously (paper Section 4.4). At each decision
    point the agent selects one of ACTION_NUMBER=5 rule-based heuristics
    (Table 2); the environment applies that heuristic to pick ONE
    (vessel, berth) pair, assigns it immediately, and then advances
    simulated time until the next decision point (or episode end).

    Reward at each step is -cost / norm(instance), where cost is the
    priority * (waiting_time + handling_time) of the vessel just scheduled
    and norm() is whichever baseline `normalization` names (see __init__) —
    the same per-decision cost increment and normalization convention used
    by BAPEnvironment.step() elsewhere in this repo.
    """

    def __init__(self, num_berths, vessel_sizes=(80, 100, 120), congestion_levels=(0.5, 1, 2), seed=None,
                 normalization='wtsp'):
        """
        Args:
            normalization: Denominator used to scale the per-step reward.
                'wtsp'        — cost of the WTSP greedy heuristic (default).
                'fcfs'        — cost of the FCFS heuristic.
                'spt'         — cost of the SPT heuristic.
                'priority'    — cost of the Priority heuristic.
                'lower_bound' — theoretical per-vessel best-case lower bound.
                'none'        — no normalization (raw cost).
            Mirrors BAPEnvironment's `normalization` option in the main repo,
            so the same axis can be swept for both approaches.
        """
        self.num_berths = num_berths
        self.vessel_sizes = vessel_sizes
        self.congestion_levels = congestion_levels
        self._seed = seed
        self.normalization = normalization
        self._train_gen = generador(num_berths, vessel_sizes, congestion_levels, seed=seed)
        self._dispatch = [
            self._select_wfcfs,
            self._select_wect,
            self._select_wedd,
            self._select_sptgi,
            self._select_gispt,
        ]
        self.state_dim = self._probe_state_dim()

    def _probe_state_dim(self):
        probe_instance = next(generador(self.num_berths, self.vessel_sizes, self.congestion_levels, seed=0))
        self.reset(probe_instance)
        return len(self.get_state())

    def instance_generator(self, seed=None):
        """Returns a fresh generator of instances honoring this env's fixed num_berths."""
        return generador(self.num_berths, self.vessel_sizes, self.congestion_levels, seed=seed)

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------

    def reset(self, instance: BAPInstance = None):
        self.instance = instance if instance is not None else next(self._train_gen)
        self.instance.reset()

        if self.normalization == 'lower_bound':
            self._norm = max(float(lower_bound(self.instance)), 1.0)
        elif self.normalization == 'none':
            self._norm = 1.0
        else:
            cost_fn = _NORM_FN.get(self.normalization, wtsp_cost)
            self._norm = max(float(cost_fn(self.instance)), 1.0)

        self.arrived_vessels = []
        self.scheduled_processing = []
        self.scheduled_finished = []
        self.current_time = 0
        self._last_reward = 0.0

        self.vessel_to_berth = {b: None for b in range(self.instance.num_berths)}
        self.to_arrive_vessels = sorted(self.instance.Vessels, key=lambda v: v.arrival_time)
        self.utilization_busy_time = {b: 0.0 for b in range(self.instance.num_berths)}

        self.update_queues()
        self._advance_to_next_decision()
        return self.get_state()

    # ------------------------------------------------------------------
    # Time / queue management
    # ------------------------------------------------------------------

    def _next_event_time(self):
        times = []
        if self.to_arrive_vessels:
            times.append(self.to_arrive_vessels[0].arrival_time)
        for b in range(self.instance.num_berths):
            v = self.vessel_to_berth[b]
            if v is not None:
                times.append(v.end_time)
        return min(times) if times else None

    def _advance_utilization(self, old_time, new_time):
        if new_time <= old_time:
            return
        for b in range(self.instance.num_berths):
            v = self.vessel_to_berth[b]
            if v is not None:
                busy_until = min(new_time, v.end_time)
                if busy_until > old_time:
                    self.utilization_busy_time[b] += busy_until - old_time

    def update_queues(self):
        while self.to_arrive_vessels and self.to_arrive_vessels[0].arrival_time <= self.current_time:
            self.arrived_vessels.append(self.to_arrive_vessels.pop(0))
        while self.scheduled_processing and self.scheduled_processing[0].end_time <= self.current_time:
            self.scheduled_finished.append(self.scheduled_processing.pop(0))
        for b in range(self.instance.num_berths):
            v = self.vessel_to_berth[b]
            if v is not None and v.end_time <= self.current_time:
                self.vessel_to_berth[b] = None

    def _free_berths(self):
        return [b for b in range(self.instance.num_berths) if self.vessel_to_berth[b] is None]

    def _advance_to_next_decision(self):
        while True:
            if self.arrived_vessels and self._free_berths():
                return
            if self.is_done():
                return
            nxt = self._next_event_time()
            if nxt is None:
                return
            self._advance_utilization(self.current_time, nxt)
            self.current_time = nxt
            self.update_queues()

    def is_done(self):
        return len(self.to_arrive_vessels) == 0 and len(self.arrived_vessels) == 0

    # ------------------------------------------------------------------
    # Rule-based action space (Table 2): WFCFS, WECT, WEDD, SPTGI, GISPT.
    # Note the paper's SPTGI/GISPT names are inverted relative to what the
    # acronyms literally spell out (SPTGI = importance first, then
    # processing time; GISPT = processing time first, then importance) —
    # kept as-is to match the paper's own naming.
    #
    # NOTE: the paper's tie-break formulas for WEDD/SPTGI/GISPT are only
    # partially legible in the extracted text (garbled subscripts). The
    # selection rules below are a best-effort, clearly-named reconstruction
    # that matches each heuristic's stated intent (earliest weighted due
    # date; greatest importance then shortest processing time; shortest
    # processing time then greatest importance) rather than a verbatim
    # transcription.
    # ------------------------------------------------------------------

    def _select_wfcfs(self, waiting, free_berths):
        v = min(waiting, key=lambda x: x.arrival_time / x.priority)
        return v, free_berths[0]

    def _select_wect(self, waiting, free_berths):
        return min(
            ((v, b) for v in waiting for b in free_berths),
            key=lambda vb: vb[0].handling_times[vb[1]] / vb[0].priority,
        )

    def _select_wedd(self, waiting, free_berths):
        # due_v,b = a_v + h_b^v (completion time if service started now)
        return min(
            ((v, b) for v in waiting for b in free_berths),
            key=lambda vb: (vb[0].arrival_time + vb[0].handling_times[vb[1]]) / vb[0].priority,
        )

    def _select_sptgi(self, waiting, free_berths):
        # Paper's "SPTGI": Greatest Importance first, Shortest Processing
        # Time as tie-break (paper's naming is inverted relative to what the
        # acronym literally spells out — kept as-is to match the paper).
        return min(
            ((v, b) for v in waiting for b in free_berths),
            key=lambda vb: (-vb[0].priority, vb[0].handling_times[vb[1]]),
        )

    def _select_gispt(self, waiting, free_berths):
        # Paper's "GISPT": Shortest Processing Time first, Greatest
        # Importance as tie-break (paper's naming is inverted relative to
        # what the acronym literally spells out — kept as-is to match the
        # paper).
        return min(
            ((v, b) for v in waiting for b in free_berths),
            key=lambda vb: (vb[0].handling_times[vb[1]], -vb[0].priority),
        )

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self, action, num_edges=0):
        waiting = self.arrived_vessels
        free_berths = self._free_berths()
        if not waiting or not free_berths:
            raise RuntimeError("step() called outside a valid decision point")

        vessel, berth = self._dispatch[int(action)](waiting, free_berths)

        # vessel.schedule() returns priority * (waiting_time + handling_time),
        # the same objective_function used throughout this repo.
        step_cost = vessel.schedule(start_time=self.current_time, berth=berth)

        waiting.remove(vessel)
        self.vessel_to_berth[berth] = vessel
        self.scheduled_processing.append(vessel)
        self.scheduled_processing.sort(key=lambda v: v.end_time)

        self.update_queues()
        self._advance_to_next_decision()

        self._last_reward = -step_cost / self._norm
        return self.get_state(), self._last_reward, self.is_done(), {}

    def get_reward(self):
        return self._last_reward

    # ------------------------------------------------------------------
    # State space (Table 1, best-effort reconstruction — see class docstring).
    # The paper splits several features by "vessel type" (3 discrete classes);
    # since this repo's instances carry a single continuous priority instead,
    # those groups are collapsed into one aggregate feature each.
    # ------------------------------------------------------------------

    def get_state(self):
        time_horizon = max(self.instance.time_horizon, 1.0)
        max_priority = max(self.instance.max_priority, 1.0)
        system_vessels = self.arrived_vessels + self.scheduled_processing

        # S1: vessels waiting
        n_wait = len(self.arrived_vessels)
        s1 = [float(np.exp(-1.0 / n_wait)) if n_wait > 0 else 0.0]

        # S2: vessels in system (waiting + being served)
        n_sys = len(system_vessels)
        s2 = [float(np.exp(-1.0 / n_sys)) if n_sys > 0 else 0.0]

        # S3: berth utilization rate (mean, std)
        if self.current_time > 0:
            util = [self.utilization_busy_time[b] / self.current_time
                    for b in range(self.instance.num_berths)]
        else:
            util = [0.0] * self.instance.num_berths
        s3 = [float(np.mean(util)), float(np.std(util))]

        # S4: priority of vessel occupying each berth, normalized (0 = free)
        s4 = [
            (self.vessel_to_berth[b].priority / max_priority) if self.vessel_to_berth[b] else 0.0
            for b in range(self.instance.num_berths)
        ]

        # S5: fraction of handling time remaining, per berth
        s5 = []
        for b in range(self.instance.num_berths):
            v = self.vessel_to_berth[b]
            if v is None:
                s5.append(0.0)
            else:
                total_h = v.handling_times[b]
                remaining = max(0.0, v.end_time - self.current_time)
                s5.append(remaining / total_h if total_h > 0 else 0.0)

        # S6/S7: per-berth waiting situation WS^v = a_v + h_b^v - t (Eq. 4-4)
        ws_per_berth = []
        for b in range(self.instance.num_berths):
            v = self.vessel_to_berth[b]
            if v is None:
                ws_per_berth.append(None)
            else:
                ws_per_berth.append((v.arrival_time + v.handling_times[b] - self.current_time) / time_horizon)
        s6 = [ws if ws is not None else 0.0 for ws in ws_per_berth]

        occupied_ws = [ws for ws in ws_per_berth if ws is not None]
        if occupied_ws:
            s7 = [min(occupied_ws), max(occupied_ws), float(np.mean(occupied_ws))]
        else:
            s7 = [0.0, 0.0, 0.0]

        # S8: system-wide vessel counts across the 4 waiting-situation buckets (Eq. 4-5)
        handling_vals = [h for row in self.instance.handling_times for h in row]
        max_h, min_h = max(handling_vals), min(handling_vals)
        buckets = [0, 0, 0, 0]
        for v in system_vessels:
            ws_v = v.arrival_time + v.min_handling_time - self.current_time
            if ws_v >= max_h:
                buckets[0] += 1
            elif ws_v >= min_h:
                buckets[1] += 1
            elif ws_v >= 0:
                buckets[2] += 1
            else:
                buckets[3] += 1
        s8 = [float(np.exp(-1.0 / n)) if n > 0 else 0.0 for n in buckets]

        vec = s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8
        return torch.tensor(vec, dtype=torch.float32)
