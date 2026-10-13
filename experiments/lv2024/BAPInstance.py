import numpy as np

def objective_function(prioridad, waiting_time, handling_time):
    return prioridad * (waiting_time + handling_time)

def lower_bound(instance) -> int:
    """
    Calculate a lower bound for the objective function of a BAP instance.
    
    Args:
        instance: BAPInstance object containing vessels and their attributes.
    """

    total_cost = 0
    for vessel in instance.Vessels:
        min_handling_time = min(vessel.handling_times)
        total_cost += objective_function(vessel.priority, 0, min_handling_time)
    return total_cost


def wtsp_cost(instance) -> float:
    """
    Simulate the WTSP (Weighted Time Slack Priority) heuristic and return
    the total objective cost.

    Replicates exactly the BAPEnvironment + WTSPAgent logic:
      - At each step, the current time is the earliest moment where at least
        one vessel has arrived AND at least one berth is free.
      - Among all (arrived vessel, free berth) pairs at that time, pick the
        one with the highest priority / handling_time score.
      - Assign immediately (no skip). Advance time as berths free up or new
        vessels arrive.

    Returns:
        float: Total objective value  sum_i priority_i * (waiting_i + handling_i)
    """
    num_vessels = instance.num_vessels
    num_berths  = instance.num_berths

    arrival_times  = list(instance.arrival_times)
    handling_times = [list(h) for h in instance.handling_times]
    priorities     = list(instance.priorities)

    berth_free_at = [0] * num_berths
    scheduled     = [False] * num_vessels
    total_cost    = 0.0

    for _ in range(num_vessels):
        unscheduled = [v for v in range(num_vessels) if not scheduled[v]]
        if not unscheduled:
            break

        # Determine current time: earliest t where some vessel has arrived
        # AND some berth is free simultaneously.
        # t = min over all (v, b) pairs of max(arrival_times[v], berth_free_at[b])
        current_time = float('inf')
        for v in unscheduled:
            for b in range(num_berths):
                t = max(arrival_times[v], berth_free_at[b])
                if t < current_time:
                    current_time = t

        # Arrived vessels at current_time: those whose arrival <= current_time
        arrived = [v for v in unscheduled if arrival_times[v] <= current_time]
        # Free berths at current_time
        free_berths = [b for b in range(num_berths) if berth_free_at[b] <= current_time]

        # Pick best (vessel, berth) by highest priority / handling_time
        best_score  = -float('inf')
        best_vessel = None
        best_berth  = None

        for v in arrived:
            for b in free_berths:
                score = priorities[v] / handling_times[v][b]
                if score > best_score:
                    best_score  = score
                    best_vessel = v
                    best_berth  = b

        if best_vessel is None:
            break

        v, b  = best_vessel, best_berth
        start = max(arrival_times[v], berth_free_at[b])
        end   = start + handling_times[v][b]
        wait  = start - arrival_times[v]

        total_cost    += priorities[v] * (wait + handling_times[v][b])
        berth_free_at[b] = end
        scheduled[v]     = True

    return max(total_cost, 1.0)  # avoid division by zero


def _simulate_greedy(instance, select_pair) -> float:
    """
    Shared skeleton for the FCFS/SPT/Priority baseline simulations below:
    same decision-point/time-advance logic as wtsp_cost, but the
    (vessel, berth) selection rule is supplied by `select_pair`.

    Args:
        select_pair: fn(arrived, free_berths, priorities, handling_times) -> (v, b)
            `arrived`/`free_berths` are lists of vessel/berth indices.
    """
    num_vessels = instance.num_vessels
    num_berths  = instance.num_berths

    arrival_times  = list(instance.arrival_times)
    handling_times = [list(h) for h in instance.handling_times]
    priorities     = list(instance.priorities)

    berth_free_at = [0] * num_berths
    scheduled     = [False] * num_vessels
    total_cost    = 0.0

    for _ in range(num_vessels):
        unscheduled = [v for v in range(num_vessels) if not scheduled[v]]
        if not unscheduled:
            break

        current_time = float('inf')
        for v in unscheduled:
            for b in range(num_berths):
                t = max(arrival_times[v], berth_free_at[b])
                if t < current_time:
                    current_time = t

        arrived     = [v for v in unscheduled if arrival_times[v] <= current_time]
        free_berths = [b for b in range(num_berths) if berth_free_at[b] <= current_time]

        v, b = select_pair(arrived, free_berths, priorities, handling_times)
        if v is None:
            break

        start = max(arrival_times[v], berth_free_at[b])
        end   = start + handling_times[v][b]
        wait  = start - arrival_times[v]

        total_cost      += priorities[v] * (wait + handling_times[v][b])
        berth_free_at[b] = end
        scheduled[v]     = True

    return max(total_cost, 1.0)  # avoid division by zero


def _best_berth_for(v, free_berths, handling_times):
    """Shortest-handling-time free berth for a fixed vessel v."""
    return min(free_berths, key=lambda b: handling_times[v][b])


def fcfs_cost(instance) -> float:
    """First Come First Served: earliest-arrived vessel, its shortest-handling free berth."""
    def select(arrived, free_berths, priorities, handling_times):
        v = min(arrived, key=lambda v: instance.arrival_times[v])
        b = _best_berth_for(v, free_berths, handling_times)
        return v, b
    return _simulate_greedy(instance, select)


def spt_cost(instance) -> float:
    """Shortest Processing Time: globally shortest handling time among all (vessel, berth) pairs."""
    def select(arrived, free_berths, priorities, handling_times):
        return min(
            ((v, b) for v in arrived for b in free_berths),
            key=lambda vb: handling_times[vb[0]][vb[1]],
        )
    return _simulate_greedy(instance, select)


def priority_cost(instance) -> float:
    """Priority: highest-priority vessel, its shortest-handling free berth."""
    def select(arrived, free_berths, priorities, handling_times):
        v = max(arrived, key=lambda v: priorities[v])
        b = _best_berth_for(v, free_berths, handling_times)
        return v, b
    return _simulate_greedy(instance, select)


class Vessel:
    def __init__(self, id:int, arrival_time:int, handling_times:list, priority:int):
        self.id             = id
        self.arrival_time   = arrival_time
        self.handling_times = handling_times
        self.priority       = priority
        self.start_time     = None
        self.end_time       = None
        self.berth_assigned = None
        self.waiting_time   = None
        # Static per-instance features (precalculated once, never change during episode)
        self.min_handling_time = float(np.min(handling_times))
        self.max_handling_time = float(np.max(handling_times))
        # Best WTSP score achievable for this vessel across all berths
        self.best_wtsp = float(max(priority / h for h in handling_times))

    def schedule(self, start_time, berth):
        self.start_time     = start_time
        self.berth_assigned = berth
        self.end_time       = self.start_time + self.handling_times[self.berth_assigned]
        self.waiting_time   = start_time - self.arrival_time
        return objective_function(self.priority, self.waiting_time, self.handling_times[berth])

    def vectorize(self, current_time: int, instance=None, norms: dict = None):
        """
        Vectorize vessel features relative to current time.

        Returns:
            [wait_norm, time_to_arrive_norm, priority_norm, best_wtsp_norm]

            wait_norm        : how long this vessel has already been waiting,
                               normalised by time_horizon. 0 for future vessels.
            time_to_arrive_norm: time until arrival (0 for already-arrived vessels).
            priority_norm    : vessel priority / max_priority.
            best_wtsp_norm   : max over berths of (priority/handling) / max_prio_per_handling.
                               Represents the best possible WTSP score for this vessel.

        Args:
            norms: Optional dict with dynamic denominator values:
                   'time_horizon', 'max_priority', 'max_prio_per_handling'.
                   When provided these override the static instance-level values so
                   that features are normalised relative to the *remaining* (not-yet-
                   scheduled) vessels rather than the full instance.
        """
        if instance is not None or norms is not None:
            _n             = norms or {}
            denom_time     = max(_n.get('time_horizon',          getattr(instance, 'time_horizon',          1.0) if instance else 1.0), 1.0)
            denom_priority = max(_n.get('max_priority',          getattr(instance, 'max_priority',          1.0) if instance else 1.0), 1.0)
            denom_wtsp     = max(_n.get('max_prio_per_handling', getattr(instance, 'max_prio_per_handling', 1.0) if instance else 1.0), 1.0)
            wait_norm           = max(0.0, current_time - self.arrival_time) / denom_time
            time_to_arrive_norm = max(0.0, self.arrival_time - current_time) / denom_time
            return [
                wait_norm,
                time_to_arrive_norm,
                self.priority   / denom_priority,
                self.best_wtsp  / denom_wtsp,
            ]

        # Fallback: unnormalised
        return [
            max(0.0, current_time - self.arrival_time),
            max(0.0, self.arrival_time - current_time),
            self.priority,
            self.best_wtsp,
        ]

class Berth:
    def __init__(self, id:int, min_priority_weight: float = 0.0, max_priority_weight: float = 0.0,
                 best_wtsp: float = 0.0):
        self.id                  = id
        self.free_at_time        = 0  # Instante de tiempo en el que la berth se queda libre
        # Static per-instance features: min/max of (priority * handling_time) over all vessels
        # for this specific berth. Precalculated once from BAPInstance.
        self.min_priority_weight = min_priority_weight
        self.max_priority_weight = max_priority_weight
        # Best WTSP score (priority/handling) achievable at this berth across all vessels
        self.best_wtsp           = best_wtsp
    
    def set_free_at_time(self, time:int):
        """Set the time when the berth will be free"""
        self.free_at_time = time
    
    def get_remaining_time(self, current_time:int):
        """Calculate remaining time until berth is available"""
        return max(0, self.free_at_time - current_time)

    def vectorize(self, current_time: int, instance=None, norms: dict = None):
        """
        Vectorize berth features.

        Returns:
            [remaining_norm, best_wtsp_norm, is_occupied]

            remaining_norm  : time until this berth is free / time_horizon. 0 if already free.
            best_wtsp_norm  : max over *remaining* vessels of (priority/handling) for this
                              berth, normalised by the dynamic max. Represents how valuable
                              this berth can still be given the vessels still to schedule.
            is_occupied     : 1.0 if currently occupied, 0.0 if free.

        Args:
            norms: Optional dict with dynamic denominator values:
                   'time_horizon', 'max_prio_per_handling', and 'berth_best_wtsp'
                   (the per-berth WTSP score computed over remaining vessels).
                   When provided these override the static instance-level values.
        """
        remaining = self.get_remaining_time(current_time)

        if instance is not None or norms is not None:
            _n          = norms or {}
            denom_time  = max(_n.get('time_horizon',          getattr(instance, 'time_horizon',          1.0) if instance else 1.0), 1.0)
            denom_wtsp  = max(_n.get('max_prio_per_handling', getattr(instance, 'max_prio_per_handling', 1.0) if instance else 1.0), 1.0)
            b_best_wtsp = _n.get('berth_best_wtsp', self.best_wtsp)
            return [
                remaining    / denom_time,
                b_best_wtsp  / denom_wtsp,
                1.0 if remaining > 0 else 0.0,
            ]

        # Fallback: unnormalised
        return [remaining, self.best_wtsp, 1.0 if remaining > 0 else 0.0]
    
class BAPInstance:
    def __init__(self, instance_data:dict):
        self.arrival_times  = instance_data["arrival_times"]
        self.handling_times = instance_data["handling_times"]
        self.priorities     = instance_data["priorities"]
        self.num_vessels    = instance_data.get("num_vessels", len(self.arrival_times))
        self.num_berths     = instance_data.get("num_berths", len(self.handling_times[0]) if self.handling_times else 0)

        self.Vessels        = [
            Vessel(
                id=i,
                arrival_time=self.arrival_times[i],
                handling_times=self.handling_times[i],
                priority=self.priorities[i]
            ) for i in range(len(self.arrival_times))
        ]
        self.mean_priority = np.mean(self.priorities) if self.priorities else 0

        # Precalculate per-berth priority-weight stats (static across the whole instance)
        # For berth b: priority_weight_i = priority_i * handling_time[i][b]
        self._berth_priority_weights = self._compute_berth_priority_weights()

        self.Berths = [
            Berth(id=i,
                  min_priority_weight=self._berth_priority_weights[i][0],
                  max_priority_weight=self._berth_priority_weights[i][1],
                  best_wtsp=self._berth_priority_weights[i][2])
            for i in range(self.num_berths)
        ]

        # ── Normalisation stats (computed once, used by the environment) ──────
        # Instance-level scale factors so GNN features are comparable across sizes.
        all_handling = [
            self.handling_times[i][b]
            for i in range(self.num_vessels)
            for b in range(self.num_berths)
        ]
        self.max_handling_time  = float(max(all_handling)) if all_handling else 1.0
        self.mean_handling_time = float(np.mean(all_handling)) if all_handling else 1.0

        self.max_priority  = float(max(self.priorities)) if self.priorities else 1.0
        self.mean_priority = float(np.mean(self.priorities)) if self.priorities else 1.0

        self.max_handling_time_per_berth = [
            float(max(self.handling_times[i][b] for i in range(self.num_vessels)))
            for b in range(self.num_berths)
        ]
        self.min_handling_time_per_berth = [
            float(min(self.handling_times[i][b] for i in range(self.num_vessels)))
            for b in range(self.num_berths)
        ]

        # Max weighted cost = max(priority * handling_time)
        all_pw = [
            self.priorities[i] * self.handling_times[i][b]
            for i in range(self.num_vessels)
            for b in range(self.num_berths)
        ]
        self.max_priority_handling = float(max(all_pw)) if all_pw else 1.0

        # Max (priority / handling_time) — denominator for the WTSP-style edge feature
        all_prio_per_handling = [
            self.priorities[i] / self.handling_times[i][b]
            for i in range(self.num_vessels)
            for b in range(self.num_berths)
        ]
        self.max_prio_per_handling = float(max(all_prio_per_handling)) if all_prio_per_handling else 1.0

        # Time horizon: latest arrival + max handling (upper bound for time scaling)
        self.time_horizon = float(max(self.arrival_times) + self.max_handling_time) if self.arrival_times else 1.0

    def _compute_berth_priority_weights(self):
        """
        For each berth b, compute (min, max) of priority_i * handling_time[i][b]
        and best WTSP score max(priority_i / handling_time[i][b]) over all vessels i.
        These are static properties of the instance.
        Returns list of (min_pw, max_pw, best_wtsp) tuples per berth.
        """
        berth_stats = []
        for b in range(self.num_berths):
            weights = [
                self.priorities[i] * self.handling_times[i][b]
                for i in range(self.num_vessels)
            ]
            wtsp_scores = [
                self.priorities[i] / self.handling_times[i][b]
                for i in range(self.num_vessels)
            ]
            berth_stats.append((float(min(weights)), float(max(weights)), float(max(wtsp_scores))))
        return berth_stats

    def reset(self):
        """
        Recreate Vessel and Berth objects from the original immutable data.
        Must be called before each episode to avoid state leaking across visits
        to the same instance (vessel.start_time, berth.free_at_time, etc.).
        """
        self.Vessels = [
            Vessel(
                id=i,
                arrival_time=self.arrival_times[i],
                handling_times=self.handling_times[i],
                priority=self.priorities[i]
            ) for i in range(self.num_vessels)
        ]
        self.Berths = [
            Berth(id=i,
                  min_priority_weight=self._berth_priority_weights[i][0],
                  max_priority_weight=self._berth_priority_weights[i][1],
                  best_wtsp=self._berth_priority_weights[i][2])
            for i in range(self.num_berths)
        ]

    @staticmethod
    def from_file(file_path: str):
        with open(file_path, 'r') as file:
            content = file.read()
        return BAPInstance.from_txt(content)
    @staticmethod
    def from_txt(instance_txt: str):
        arrival_times = []
        handling_times = []
        priorities     = []
        lines = instance_txt.splitlines()
        num_vessels = int(lines.pop(0).strip())
        for _ in range(num_vessels):
            data = lines.pop(0)
            tokens = data.split()
            tokens.pop(0) # id
            # print(tokens)
            arrival_times.append(int(tokens.pop(0))) # arrival time
            tokens.pop(-1) # id track, not important just for format
            tokens.pop(0) # L, not used here
            priorities.append(int(tokens.pop(-1))) # priority
            
            vessel_handling_times = []
            for token in tokens:
                vessel_handling_times.append(int(token.replace("[", "").replace("]", "").replace(",", "")))
            handling_times.append(vessel_handling_times)
        num_berths = int(lines.pop(0))
        instance_data = {
            "arrival_times": arrival_times,
            "handling_times": handling_times,
            "priorities": priorities,
            "num_vessels": num_vessels,
            "num_berths": num_berths
        }

        instance = BAPInstance(instance_data)

        return instance
    
if __name__ == "__main__":
    file_path = "./instances-small/instance_1_10v5b.txt"
    
    instance = BAPInstance.from_txt(file_path)
    print(instance.num_vessels)
