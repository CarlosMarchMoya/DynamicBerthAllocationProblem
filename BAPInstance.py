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
        min_handling_time = vessel.min_handling_time  # over compatible berths only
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
                if not instance.compatible[v][b]:
                    continue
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


class Vessel:
    def __init__(self, id:int, arrival_time:int, handling_times:list, priority:int,
                 compatible:list = None):
        self.id             = id
        self.arrival_time   = arrival_time
        self.handling_times = handling_times
        self.priority       = priority
        # compatible[b] is False if the vessel cannot be served at berth b
        self.compatible     = compatible if compatible is not None else [True] * len(handling_times)
        self.start_time     = None
        self.end_time       = None
        self.berth_assigned = None
        self.waiting_time   = None
        # Static per-instance features (precalculated once, never change during episode)
        compatible_handling = [h for h, ok in zip(handling_times, self.compatible) if ok]
        self.min_handling_time = float(np.min(compatible_handling))
        self.max_handling_time = float(np.max(compatible_handling))
        # Best WTSP score achievable for this vessel across its compatible berths
        self.best_wtsp = float(max(priority / h for h in compatible_handling))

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
        self.free_at_time        = 0  # time at which the berth becomes free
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
        # compatible[v][b] is False for vessel-berth pairs that cannot be used
        # (e.g. benchmark instances with incompatible berths); all True by default.
        self.compatible     = instance_data.get("compatible") or [[True] * self.num_berths
                                                                   for _ in range(self.num_vessels)]

        self.Vessels        = [
            Vessel(
                id=i,
                arrival_time=self.arrival_times[i],
                handling_times=self.handling_times[i],
                priority=self.priorities[i],
                compatible=self.compatible[i]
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
            if self.compatible[i][b]
        ]
        self.max_handling_time  = float(max(all_handling)) if all_handling else 1.0
        self.mean_handling_time = float(np.mean(all_handling)) if all_handling else 1.0

        self.max_priority  = float(max(self.priorities)) if self.priorities else 1.0
        self.mean_priority = float(np.mean(self.priorities)) if self.priorities else 1.0

        # Max weighted cost = max(priority * handling_time)
        all_pw = [
            self.priorities[i] * self.handling_times[i][b]
            for i in range(self.num_vessels)
            for b in range(self.num_berths)
            if self.compatible[i][b]
        ]
        self.max_priority_handling = float(max(all_pw)) if all_pw else 1.0

        # Max (priority / handling_time) — denominator for the WTSP-style edge feature
        all_prio_per_handling = [
            self.priorities[i] / self.handling_times[i][b]
            for i in range(self.num_vessels)
            for b in range(self.num_berths)
            if self.compatible[i][b]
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
                if self.compatible[i][b]
            ]
            wtsp_scores = [
                self.priorities[i] / self.handling_times[i][b]
                for i in range(self.num_vessels)
                if self.compatible[i][b]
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
                priority=self.priorities[i],
                compatible=self.compatible[i]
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
    
INCOMPATIBLE = 99999  # handling time marking an incompatible vessel-berth pair in DBAP files


def from_dbap_file(file_path: str) -> "BAPInstance":
    """
    Read a dynamic BAP benchmark instance (Kramer, Lalla-Ruiz, Iori & Voss format):
        n, m, arrival times (n), berth opening times (m), handling times (n x m,
        99999 = incompatible), berth closing times (m), vessel deadlines (n),
        vessel weights (n).
    Returns a BAPInstance with
      - vessels sorted by arrival time (the environment assumes this order);
        `original_ids[k]` is the 0-based position in the file of vessel k;
      - incompatible pairs in `compatible`;
      - arrivals before the (common) berth opening time moved to that time: this
        does not change any decision, and the waiting it removes is a constant,
        stored in `objective_offset` (add it to the objective to recover the
        benchmark's value);
      - `deadlines` and `berth_closing` kept for feasibility checks.
    """
    with open(file_path) as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    n, m = int(lines[0]), int(lines[1])
    arrivals = list(map(int, lines[2].split()))
    opening = list(map(int, lines[3].split()))
    handling = [list(map(int, lines[4 + i].split())) for i in range(n)]
    closing = list(map(int, lines[4 + n].split()))
    rest = list(map(int, lines[5 + n].split()))
    deadlines, weights = rest[:n], rest[n:]
    if len(set(opening)) != 1:
        raise ValueError("berth opening times differ; only a common opening time is supported")
    open_time = opening[0]

    order = sorted(range(n), key=lambda v: arrivals[v])
    shifted = [max(arrivals[v], open_time) for v in order]
    instance = BAPInstance({
        "arrival_times":  shifted,
        "handling_times": [handling[v] for v in order],
        "priorities":     [weights[v] for v in order],
        "compatible":     [[h != INCOMPATIBLE for h in handling[v]] for v in order],
        "num_vessels":    n,
        "num_berths":     m,
    })
    instance.original_ids = order
    instance.objective_offset = sum(weights[v] * (s - arrivals[v]) for v, s in zip(order, shifted))
    instance.deadlines = [deadlines[v] for v in order]
    instance.berth_closing = closing
    return instance


if __name__ == "__main__":
    file_path = "./instances-small/instance_1_10v5b.txt"
    
    instance = BAPInstance.from_txt(file_path)
    print(instance.num_vessels)
