from BAPInstance import BAPInstance
import os
import copy
import numpy as np
from typing import List, Tuple, Dict
from BAPInstance import Vessel, Berth, lower_bound, wtsp_cost
from generator import generate_instance_exponential

class State:
    def __init__(self, instance):
        self.instance = instance
        self.last_current_time = 0
        self.current_time      = 0
        self.arrived_vessels   = []
        self.to_arrive_vessels = []
        self.vessel_to_berth   = {}
    
    def set_current_time(self, time:int):
        self.last_current_time = self.current_time
        self.current_time      = time

    def update_state(self, arrived_vessels: List[Vessel], to_arrive_vessels: List[Vessel], 
                     vessel_to_berth: Dict[int, Vessel]):
        """Update the internal state with current vessel and berth information"""
        self.arrived_vessels   = arrived_vessels
        self.to_arrive_vessels = to_arrive_vessels
        self.vessel_to_berth   = vessel_to_berth

class BAPEnvironment:
    def __init__(self, instance_directory: str = None, RoundRobin: bool = True, generator = False,
                 skip_streak_penalty: float = 0.0, normalization: str = 'wtsp',
                 dynamic_norms: bool = False):
        """
        Args:
            normalization: Denominator used to normalise rewards and wait_cost_norm edge feature.
                'wtsp'        — cost of the WTSP greedy heuristic (default).
                'fcfs'        — cost of the FCFS (First Come First Served) heuristic.
                'spt'         — cost of the SPT (Shortest Processing Time) heuristic.
                'priority'    — cost of the Priority heuristic.
                'lower_bound' — theoretical lower bound (tightest, reward ≥ 1 when optimal).
                'none'        — no normalization.
        """
        self.instance_directory  = instance_directory
        self.RoundRobin          = RoundRobin
        self.generator           = generator
        self.instance            = None
        self.skip_streak_penalty = skip_streak_penalty
        self.normalization       = normalization
        self.dynamic_norms       = dynamic_norms
        # When False, step()/reset() return None instead of building the state
        # graph. Used for rollouts whose state is never read (e.g. the heuristic
        # episode that computes the reward-normalization reference cost).
        self.build_state         = True

        if instance_directory is not None:
            self.instance_files = [f for f in os.listdir(instance_directory) if f.endswith('.txt')]
            self.count_file     = 0

    def reset(self, instance: BAPInstance = None):
        # Reset the environment to its initial state
        self.arrived_vessels         = []
        self.to_arrive_vessels       = []
        self.scheduled_processing    = []
        self.scheduled_finished      = []

        self.objective_function      = (0, 0)  # (waiting_time, handling_time)
        self.skip_actions_streak     = 0
        self.forbidden_edges_after_skip = set()
        self.vessel_waiting_time_counted = {}

        if instance is not None:
            self.instance = instance
        else:
            self.instance = next(self.load_instance(None))

        # Regenerate Vessel/Berth objects from raw data to avoid state
        # leaking across multiple visits to the same instance.
        self.instance.reset()
        
        self.vessel_to_berth = {
            berth:None
            for berth in range(self.instance.num_berths)
        }

        self.to_arrive_vessels = [v for v in self.instance.Vessels]
        
        self.Vessels = [v for v in self.to_arrive_vessels]
        self.Berths   = [b for b in self.instance.Berths]
        self.state = State(self.instance)
        self.update_queues()

        # Static per-episode arrays for the vectorised state graph, indexed by
        # vessel id: only waiting costs and edge status change between steps.
        num_berths = self.instance.num_berths
        self._arrival_arr  = np.array([v.arrival_time for v in self.Vessels], dtype=np.float64)
        # Arrival time known to the agent for vessels that have not arrived yet:
        # the announced ETA if the instance has one (arrival uncertainty, see
        # uncertainty.py), otherwise the actual arrival time.
        eta = getattr(self.instance, "eta", None)
        self._eta_arr = (np.array(eta, dtype=np.float64) if eta is not None else self._arrival_arr)
        self._priority_arr = np.array([v.priority     for v in self.Vessels], dtype=np.float64)
        self._best_wtsp_arr = np.array([v.best_wtsp   for v in self.Vessels], dtype=np.float64)
        self._handling_mat = np.array([v.handling_times for v in self.Vessels],
                                      dtype=np.float64).reshape(-1, num_berths)
        self._prio_per_handling_mat = self._priority_arr[:, None] / self._handling_mat
        # Incompatible (vessel, berth) pairs get no edge in the state graph, so
        # they are never selectable.
        self._compatible_mat = np.array([v.compatible for v in self.Vessels],
                                        dtype=bool).reshape(-1, num_berths)
        self._all_compatible = bool(self._compatible_mat.all())

        # Cache normalisation denominator once per episode.
        # Used to scale rewards and the wait_cost_norm edge feature.
        # Import lazily to avoid circular import (evaluate_all imports BAPEnvironment).
        from evaluate_all import WTSPAgent, FCFSAgent, SPTAgent, PriorityAgent

        _AGENT_MAP = {
            'wtsp':     WTSPAgent,
            'fcfs':     FCFSAgent,
            'spt':      SPTAgent,
            'priority': PriorityAgent,
        }

        if self.normalization == 'lower_bound':
            self._reference_cost = max(float(lower_bound(self.instance)), 1.0)
        elif self.normalization == 'none':
            self._reference_cost = 1.0  # No normalization; reward is raw cost
        else:
            agent_cls = _AGENT_MAP.get(self.normalization, WTSPAgent)
            tmp_env   = BAPEnvironment(normalization='lower_bound')
            tmp_env.build_state = False  # heuristics never read the state graph
            tmp_env.reset(copy.deepcopy(self.instance))
            agent_cls(tmp_env).solve()
            self._reference_cost = max(float(sum(tmp_env.objective_function)), 1.0)

        # ── Incremental dynamic-norm trackers ─────────────────────────────────
        # Only initialised when dynamic_norms=True; skipped entirely otherwise
        # to avoid paying the O(n×m) setup cost on every episode reset.
        if self.dynamic_norms:
            all_remaining = list(self.arrived_vessels) + list(self.to_arrive_vessels)
            if all_remaining:
                self._dyn_max_priority          = float(max(v.priority          for v in all_remaining))
                self._dyn_max_prio_per_handling = float(max(v.best_wtsp         for v in all_remaining))
                self._dyn_max_handling_time     = float(max(v.max_handling_time for v in all_remaining))
                self._dyn_berth_best_wtsp = [
                    float(max(v.priority / v.handling_times[b] for v in all_remaining))
                    for b in range(self.instance.num_berths)
                ]
            else:
                self._dyn_max_priority          = float(self.instance.max_priority)
                self._dyn_max_prio_per_handling = float(self.instance.max_prio_per_handling)
                self._dyn_max_handling_time     = float(self.instance.max_handling_time)
                self._dyn_berth_best_wtsp = [
                    float(self.instance.Berths[b].best_wtsp)
                    for b in range(self.instance.num_berths)
                ]

        return self.get_state()

    def skip(self):
        """
        Skip action: advance time to next event.
        Records which (vessel_id, berth_id) edges were available so they are forbidden in next decision.
        An edge is available if the vessel is in arrived_vessels AND the berth is free.
        """
        # Add all currently available edges (vessel arrived AND berth free) to forbidden set.
        for vessel in self.arrived_vessels:
            for berth_id in range(self.instance.num_berths):
                if self.vessel_to_berth[berth_id] is None and vessel.compatible[berth_id]:
                    self.forbidden_edges_after_skip.add((vessel.id, berth_id))
        
        # Advance time to next event
        last_time = self.state.current_time

        # Start with next vessel arrival (infinity if none remain)
        current_time = self.to_arrive_vessels[0].arrival_time if self.to_arrive_vessels else float('inf')

        # Consider also when occupied berths will free up
        for berth in range(self.instance.num_berths):
            if self.vessel_to_berth[berth]:
                next_free_time = self.vessel_to_berth[berth].end_time
                if next_free_time < current_time:
                    current_time = next_free_time

        # If no meaningful event found (no arrivals and no occupied berths), cannot skip
        if current_time == float('inf'):
            return

        self.state.set_current_time(current_time)
        return current_time - last_time

    def skip_is_dominated(self):
        """
        Returns True if the skip action is dominated by an available assignment.

        A skip advances time by `time_increment` and incurs a waiting cost of
        time_increment * sum(priority_i for all waiting vessels).  If that cost
        is greater than or equal to the minimum handling cost achievable right
        now (min over free-berth / arrived-vessel pairs of priority * handling_time),
        there is always a better-or-equal assignment to make, so skip should be
        forbidden.

        Returns:
            bool: True if skip is dominated (should be masked), False otherwise.
        """
        # Compute the time the skip would advance
        next_time = self.to_arrive_vessels[0].arrival_time if self.to_arrive_vessels else float('inf')
        for berth in range(self.instance.num_berths):
            if self.vessel_to_berth[berth]:
                next_free_time = self.vessel_to_berth[berth].end_time
                if next_free_time < next_time:
                    next_time = next_free_time

        if next_time == float('inf'):
            return True  # No event to skip to — skip is meaningless

        time_increment = next_time - self.state.current_time

        # Waiting cost the skip would generate for all currently waiting vessels
        skip_waiting_cost = time_increment * sum(v.priority for v in self.arrived_vessels)

        # Minimum immediate assignment cost: priority * handling_time for any
        # arrived vessel assigned to a currently free berth that is not forbidden
        min_assignment_cost = float('inf')
        for vessel in self.arrived_vessels:
            for berth_id in range(self.instance.num_berths):
                if self.vessel_to_berth[berth_id] is None and vessel.compatible[berth_id] and \
                        (vessel.id, berth_id) not in self.forbidden_edges_after_skip:
                    cost = vessel.priority * vessel.handling_times[berth_id]
                    if cost < min_assignment_cost:
                        min_assignment_cost = cost

        # If there are no actionable assignments (all free berths are forbidden),
        # skip is not dominated — the agent must skip to unlock new options.
        if min_assignment_cost == float('inf'):
            return False

        return skip_waiting_cost >= min_assignment_cost
    
    def calculate_waiting_cost_increment(self):
        """
        Calculate the increment in waiting cost for all vessels currently waiting.
        Only counts the NEW waiting time since last check to avoid double counting.
        
        Returns:
            float: Increment in weighted waiting time
        """
        waiting_increment = 0.0
        
        for vessel in self.arrived_vessels:
            # Current waiting time for this vessel
            current_waiting = self.state.current_time - vessel.arrival_time
            
            # Last waiting time we counted for this vessel
            last_counted = self.vessel_waiting_time_counted.get(vessel.id, 0.0)
            
            # Increment is the difference (new waiting time since last check)
            increment = current_waiting - last_counted
            
            # Add weighted increment
            waiting_increment += increment * vessel.priority
            
            # Update tracked waiting time
            self.vessel_waiting_time_counted[vessel.id] = current_waiting
        
        return waiting_increment

    def _remove_vessel_from_dyn_norms(self, vessel: Vessel):
        """
        Update the incremental dynamic-norm trackers after `vessel` has been
        removed from arrived_vessels (i.e. just scheduled).

        Complexity:
          - O(1)  when the vessel was NOT the current maximum for a quantity.
          - O(n)  only when it WAS the maximum — happens at most n times per episode,
                  giving O(n²) total in the worst case, the same as before but now
                  the common case (not the max) is essentially free.

        Remaining vessels for recomputation = arrived_vessels + to_arrive_vessels,
        both of which have already been updated before this call.
        """
        remaining = list(self.arrived_vessels) + list(self.to_arrive_vessels)

        if vessel.priority >= self._dyn_max_priority:
            self._dyn_max_priority = float(max(
                (v.priority for v in remaining), default=1.0
            ))

        if vessel.best_wtsp >= self._dyn_max_prio_per_handling:
            self._dyn_max_prio_per_handling = float(max(
                (v.best_wtsp for v in remaining), default=1.0
            ))

        if vessel.max_handling_time >= self._dyn_max_handling_time:
            self._dyn_max_handling_time = float(max(
                (v.max_handling_time for v in remaining), default=1.0
            ))

        for b in range(self.instance.num_berths):
            if vessel.priority / vessel.handling_times[b] >= self._dyn_berth_best_wtsp[b]:
                self._dyn_berth_best_wtsp[b] = float(max(
                    (v.priority / v.handling_times[b] for v in remaining), default=0.0
                ))

    def step(self, action, num_edges=0):
        vessel_idx, berth = action
        # coste_de_oportunidad = min([v.priority *v.handling_times[berth] for v in self.arrived_vessels for b in range(self.instance.num_berths)])

        if vessel_idx == -1:
            # Skip action: advance time and calculate waiting cost for vessels that continue waiting
            time_increment = self.skip()
            self.update_queues()
            
            # Calculate the waiting cost increment for all vessels that waited during SKIP
            # This waiting time is attributed to the SKIP action
            waiting_increment = self.calculate_waiting_cost_increment()
            self.objective_function = (
                self.objective_function[0] + waiting_increment, 
                self.objective_function[1]
            )
            reward = -(waiting_increment) / self._reference_cost - self.skip_streak_penalty * self.skip_actions_streak

            self.skip_actions_streak += 1

            return self.get_state(), reward, self.is_done(), {}

        vessel = self.arrived_vessels[vessel_idx]

        start_time = self.state.current_time
        # If the berth is occupied
        if self.vessel_to_berth[berth]:
            start_time = self.vessel_to_berth[berth].end_time
        
        # IMPORTANT: vessel cannot start before it arrives
        # This ensures waiting_time is always >= 0
        start_time = max(start_time, vessel.arrival_time)
        
        # Schedule the vessel
        cost = vessel.schedule(start_time, berth)
        self.vessel_to_berth[berth] = vessel
        
        # Get the waiting time and handling time for this scheduled vessel
        waiting_time_for_vessel = vessel.waiting_time  # start_time - arrival_time
        handling_time_for_berth = vessel.handling_times[berth]
        
        waiting_cost_for_vessel = waiting_time_for_vessel * vessel.priority
        handling_cost = handling_time_for_berth * vessel.priority
        
        # Update objective: add ONLY handling time for the scheduled vessel.
        # The vessel's waiting cost will be captured by calculate_waiting_cost_increment()
        # called after update_queues() below, once time has advanced.
        self.objective_function = (
            self.objective_function[0],
            self.objective_function[1] + handling_cost
        )
        
        # Remove this vessel from waiting tracking (it's now scheduled)
        if vessel.id in self.vessel_waiting_time_counted:
            del self.vessel_waiting_time_counted[vessel.id]
        
        # Remove all forbidden edges involving this vessel OR this berth
        vessel_id = vessel.id
        self.forbidden_edges_after_skip = {
            (v_id, b_id) for (v_id, b_id) in self.forbidden_edges_after_skip 
            if v_id != vessel_id and b_id != berth
        }
        
        # Update berth's free_at_time
        self.instance.Berths[berth].set_free_at_time(vessel.end_time)
        self.arrived_vessels.pop(vessel_idx)
        self.scheduled_processing.append(vessel)
        # Update incremental dynamic-norm trackers — O(1) amortised, only when needed
        if self.dynamic_norms:
            self._remove_vessel_from_dyn_norms(vessel)
        
        # IMPORTANT: Before updating time, the current state has no waiting increment yet
        # But after update_current_time(), if time advances, all waiting vessels accumulate more waiting
        old_time = self.state.current_time
        self.update_current_time()
        time_increment = self.state.current_time - old_time
        
        # If time advanced, first bring in any vessels that arrived during the jump,
        # then calculate the waiting cost for ALL vessels waiting at the new time
        # (including those that just arrived and are already waiting for a free berth).
        if time_increment > 0:
            self.update_queues()
            waiting_increment = self.calculate_waiting_cost_increment()
            self.objective_function = (
                self.objective_function[0] + waiting_increment,
                self.objective_function[1]
            )
        else:
            waiting_increment = 0.0
            self.update_queues()
        
        self.skip_actions_streak = 0
        # Cost for this action: 
        # - handling_cost: handling time for the scheduled vessel
        # - waiting_increment: additional waiting time for other vessels (if time advanced)
        total_cost = handling_cost + waiting_increment

        # Auto-advance: if arrived vessels exist but every free berth is forbidden by
        # a previous skip (i.e. there are no legal assignments), advance time
        # automatically until at least one non-forbidden option opens up.
        # This avoids forcing the agent to make a semantically empty skip step.
        while self.arrived_vessels and not self.is_done():
            free_non_forbidden = any(
                self.vessel_to_berth[b] is None
                and v.compatible[b]
                and (v.id, b) not in self.forbidden_edges_after_skip
                for v in self.arrived_vessels
                for b in range(self.instance.num_berths)
            )
            if free_non_forbidden:
                break
            # All legal options are blocked: advance time implicitly (like skip)
            time_delta = self.skip()
            if time_delta is None or time_delta == 0:
                break
            self.update_queues()
            auto_wait = self.calculate_waiting_cost_increment()
            self.objective_function = (
                self.objective_function[0] + auto_wait,
                self.objective_function[1]
            )
            total_cost += auto_wait

        return self.get_state(), -total_cost / self._reference_cost, self.is_done(), {}

    def is_done(self):
        return len(self.to_arrive_vessels) == 0 and len(self.arrived_vessels) == 0

    def update_current_time(self):
        min_free_time = 2**31
        for berth in range(self.instance.num_berths):
            next_free_time = self.vessel_to_berth[berth].end_time if self.vessel_to_berth[berth] else self.state.current_time
            if next_free_time == self.state.current_time:
                min_free_time = self.state.current_time
                break
            elif next_free_time < min_free_time:
                min_free_time = next_free_time

        if self.arrived_vessels and min_free_time == self.state.current_time:
            return
        
        if self.arrived_vessels:
            # vessels are waiting, but no berth is free
            self.state.set_current_time(min_free_time)
        else:
            min_next_vessel_time = self.to_arrive_vessels[0].arrival_time if self.to_arrive_vessels else self.state.current_time
            # no vessel is waiting, but some berths are free
            if min_free_time == self.state.current_time:
                self.state.set_current_time(min_next_vessel_time)
            # no vessel is waiting and no berth is free
            else:
                self.state.set_current_time(max(min_free_time, min_next_vessel_time))  


    def get_state(self) -> Dict:
        """Return the unified graph representing the current environment state
        (None when build_state is False)."""
        if not self.build_state:
            return None
        return self._create_unified_graph()

    def _create_unified_graph(self) -> Dict:
        """
        Build a single bipartite graph with:
          - arrived vessels first, then to_arrive vessels
          - actual remaining time for berths (based on current_time)
          - one-hot edge status encoding

        Edge features: [wtsp_score_norm, wait_cost_norm, valid, illegal_skip, future, handling_norm]
          - wtsp_score_norm  = (priority/handling_time) / max(priority/handling)  ∈ [0,1]
            (the WTSP ranking score — the primary signal for assignment quality)
          - wait_cost_norm   = max(0, current_time - arrival_time) * priority / wtsp_cost  ∈ [0,∞)
            (weighted waiting cost already accumulated by this vessel, normalised by the
             WTSP baseline cost — directly signals urgency to assign now vs skip)
          - handling_norm    = handling_time[v][b] / max_handling_time  ∈ [0,1]
            (how long this specific vessel-berth assignment would take)
          Each edge belongs to exactly one of three mutually exclusive categories:
            valid        [1,0,0,0] – vessel has arrived, berth is free, not forbidden after skip.
                                   This edge is an immediately actionable assignment.
            berth_occupied [0,1,0,0] – vessel has arrived, berth is occupied.
                                   The assignment exists but is blocked by the berth-occupied constraint.
            illegal_skip [0,0,1,0] – vessel has arrived, berth is free, BUT forbidden after skip.
                                   The assignment exists but is blocked by the skip rule.
            future       [0,0,0,1] – vessel has NOT yet arrived (to_arrive), regardless of berth.
                                   The assignment is a future option.
          Note: if the berth is occupied the edge is still classified as illegal_skip or future
          based on the vessel's arrival status (the berth-occupied constraint is always masked
          in the action mask regardless of category).
        """
        num_berths    = self.instance.num_berths
        current_time  = self.state.current_time
        num_arrived   = len(self.arrived_vessels)

        # --- Vessel nodes (arrived first, then future) ---
        all_vessels = list(self.arrived_vessels) + list(self.to_arrive_vessels)
        num_vessels = len(all_vessels)
        ids = np.fromiter((v.id for v in all_vessels), dtype=np.int64, count=num_vessels)

        # --- Normalisation denominators ---
        # dynamic_norms=True : use incrementally-tracked values over *remaining* vessels (O(1)).
        # dynamic_norms=False: use full-instance static values computed once at construction.
        if self.dynamic_norms:
            norms = {
                'time_horizon':          self.instance.time_horizon,
                'max_priority':          max(self._dyn_max_priority,          1.0),
                'max_prio_per_handling': max(self._dyn_max_prio_per_handling, 1.0),
                'max_handling_time':     max(self._dyn_max_handling_time,     1.0),
            }
            berth_best_wtsp_list = list(self._dyn_berth_best_wtsp)
        else:
            norms = {
                'time_horizon':          self.instance.time_horizon,
                'max_priority':          max(self.instance.max_priority,          1.0),
                'max_prio_per_handling': max(self.instance.max_prio_per_handling, 1.0),
                'max_handling_time':     max(self.instance.max_handling_time,     1.0),
            }
            berth_best_wtsp_list = [b.best_wtsp for b in self.instance.Berths]

        # Convenience shortcuts for edge feature normalisation
        denom_handling          = norms['max_handling_time']
        denom_prio_per_handling = norms['max_prio_per_handling']

        # Vectorised equivalent of Vessel.vectorize() for every vessel:
        # [wait_norm, time_to_arrive_norm, priority_norm, best_wtsp_norm]
        arrival  = self._arrival_arr[ids]
        priority = self._priority_arr[ids]
        waited   = np.maximum(0.0, current_time - arrival)
        # time until arrival: from the (announced) ETA, and 0 once the vessel has arrived
        time_to_arrive = np.maximum(0.0, self._eta_arr[ids] - current_time)
        time_to_arrive[:num_arrived] = 0.0
        denom_time = max(norms['time_horizon'], 1.0)
        node_features_vessels = np.stack([
            waited / denom_time,
            time_to_arrive / denom_time,
            priority / max(norms['max_priority'], 1.0),
            self._best_wtsp_arr[ids] / max(norms['max_prio_per_handling'], 1.0),
        ], axis=1).reshape(num_vessels, 4)

        # --- Berth nodes ---
        node_features_berths = []
        for berth_id in range(num_berths):
            berth       = self.instance.Berths[berth_id]
            berth_norms = {**norms, 'berth_best_wtsp': berth_best_wtsp_list[berth_id]}
            node_features_berths.append(berth.vectorize(current_time, self.instance, norms=berth_norms))

        # --- Edges: all (vessel, berth) pairs, vessel-major order ---
        # One-hot status per edge:
        #   future       [0, 0, 1] – vessel not yet arrived
        #   illegal_skip [0, 1, 0] – arrived, but (vessel, berth) forbidden after a skip
        #   valid        [1, 0, 0] – arrived and not forbidden
        status = np.zeros((num_vessels, num_berths, 3), dtype=np.float64)
        status[num_arrived:, :, 2] = 1.0
        status[:num_arrived, :, 0] = 1.0
        if self.forbidden_edges_after_skip and num_arrived:
            row_of_id = {v.id: row for row, v in enumerate(self.arrived_vessels)}
            for v_id, b_id in self.forbidden_edges_after_skip:
                row = row_of_id.get(v_id)
                if row is not None:
                    status[row, b_id] = (0.0, 1.0, 0.0)

        wait_cost = waited * priority / self._reference_cost               # wait_cost_norm
        edge_features = np.concatenate([
            (self._prio_per_handling_mat[ids] / denom_prio_per_handling)[:, :, None],  # wtsp_score_norm
            np.broadcast_to(wait_cost[:, None, None], (num_vessels, num_berths, 1)),
            status,
            (self._handling_mat[ids] / denom_handling)[:, :, None],                   # handling_norm
        ], axis=2).reshape(num_vessels * num_berths, 6)
        edge_index = np.stack([
            np.repeat(np.arange(num_vessels), num_berths),
            np.tile(np.arange(num_berths), num_vessels),
        ], axis=1)
        if not self._all_compatible:
            keep = self._compatible_mat[ids].reshape(-1)
            edge_features, edge_index = edge_features[keep], edge_index[keep]

        return {
            'node_features_vessels': node_features_vessels,
            'node_features_berths':  node_features_berths,
            'edge_index':            edge_index,
            'edge_features':         edge_features,
            'num_arrived':           num_arrived,
        }


    def update_queues(self):
        # Update queue of vessels that have arrived
        while self.to_arrive_vessels and self.to_arrive_vessels[0].arrival_time <= self.state.current_time:
            self.arrived_vessels.append(self.to_arrive_vessels.pop(0))

        # Update queue of vessels that have been scheduled and have leave the port
        while self.scheduled_processing and self.scheduled_processing[0].end_time <= self.state.current_time:
            self.scheduled_finished.append(self.scheduled_processing.pop(0))

        for berth in self.vessel_to_berth:
            if self.vessel_to_berth[berth] and self.vessel_to_berth[berth].end_time <= self.state.current_time:
                self.vessel_to_berth[berth] = None


    def load_instance(self, instance:BAPInstance=None):
        if instance is None:
            if self.instance_directory is None:
                raise ValueError("Instance directory must be provided if no instance is given.")

            instance_path   = os.path.join(self.instance_directory, self.instance_files[self.count_file])
            instance        = BAPInstance.from_file(instance_path)
            self.count_file = (self.count_file + 1) % len(self.instance_files)
        yield instance

def generador(visits_per_set: int = 2):
    """
    Yields batches of BAPInstance objects for training.

    Each batch contains one instance per configuration (12 total).
    The same batch is yielded `visits_per_set` times before a new batch
    is generated with the next seeds, so instances are never repeated.

    Args:
        visits_per_set: How many times each batch is yielded before generating a new one.

    Yields:
        list[BAPInstance]: the current batch (all 12 instances)
    """
    # Small training configurations — ~half the berths
    configuraciones = [
        (10, 3, 0.5), (10, 3, 0.5),
        (30, 5, 0.5), (30, 5, 0.5),
        (10, 3, 1), (10, 3, 1),
        (30, 5, 1), (30, 5, 1),
        (10, 3, 2), (10, 3, 2),
        (30, 5, 2), (30, 5, 2),
    ]
    # C_values = [0.5, 1, 2]

    global_seed_counter = 10000  # strictly increasing so batches are never repeated

    while True:

        batch = []
        for i, (num_vessels, num_berths, c) in enumerate(configuraciones):
            global_seed_counter += 1 # unique, reproducible seed
            instance_txt = generate_instance_exponential(
                num_vessels=num_vessels,
                num_berths=num_berths,
                seed=global_seed_counter,
                C=c,
            )
            batch.append(BAPInstance.from_txt(instance_txt))

        for _ in range(visits_per_set):
            yield batch


if __name__ == "__main__":
    BAPEnvironment("./instances-small")
