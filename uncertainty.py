"""
Arrival-time uncertainty for the BAP environment.

The arrival times of an instance are treated as the announced ETAs. At every
reset, UncertainBAPEnvironment draws the actual arrival of each vessel as

    a_v = max(0, round(eta_v + delta_v)),

with delta_v i.i.d. of mean 0 and standard deviation sigma = beta * I_bar,
I_bar being the mean time between consecutive ETAs of the instance, so that a
vessel moves past about beta other vessels in the arrival order, whatever the
size and congestion of the instance. Three shapes are available:

    normal   delta ~ N(0, sigma^2)
    uniform  delta ~ U[-sqrt(3) sigma, sqrt(3) sigma]
    skewed   delta = E - sigma, E ~ Exp(mean sigma)   (frequent small early
             arrivals, occasional long delays)

The simulation (queues, waiting, objective) uses the actual arrivals. The agent
only observes the ETA of the vessels that have not arrived yet: the actual
arrival is revealed when the vessel arrives. Nothing derived from the actual
arrivals is exposed before that: the time normalization uses the ETA-based
horizon, and the skip-dominance mask uses ETAs.

Noise is drawn from the environment's own RNG (so it never touches the global
NumPy RNG used to shuffle training batches), except for instances that carry a
`noise_seed` attribute (validation/test), whose realization is then fixed.
"""
import numpy as np

from BAPEnvironment import BAPEnvironment
from BAPInstance import BAPInstance

DISTRIBUTIONS = ("normal", "uniform", "skewed")


def sample_deviations(distribution, sigma, n, rng):
    """n i.i.d. deviations of mean 0 and standard deviation sigma."""
    if distribution == "normal":
        return rng.normal(0.0, sigma, n)
    if distribution == "uniform":
        half_width = np.sqrt(3.0) * sigma
        return rng.uniform(-half_width, half_width, n)
    if distribution == "skewed":
        return rng.exponential(sigma, n) - sigma
    raise ValueError(f"unknown distribution '{distribution}' (expected one of {DISTRIBUTIONS})")


def mean_interarrival(eta):
    """Mean time between consecutive ETAs (0 for fewer than two vessels)."""
    eta = np.sort(np.asarray(eta, dtype=float))
    return float((eta[-1] - eta[0]) / (len(eta) - 1)) if len(eta) > 1 else 0.0


def realize_instance(instance, distribution, beta, rng):
    """
    Instance whose arrival times are the actual arrivals, with vessels sorted
    by actual arrival (the environment requires it); its `eta` attribute holds
    the announced arrival of each vessel, in the same order.
    """
    n, m = instance.num_vessels, instance.num_berths
    eta = np.asarray(instance.arrival_times, dtype=float)
    sigma = beta * mean_interarrival(eta)
    actual = np.maximum(0, np.rint(eta + sample_deviations(distribution, sigma, n, rng))).astype(int)
    order = np.argsort(actual, kind="stable")
    realized = BAPInstance({
        "arrival_times":  [int(actual[v]) for v in order],
        "handling_times": [instance.handling_times[v] for v in order],
        "priorities":     [instance.priorities[v] for v in order],
        "compatible":     [instance.compatible[v] for v in order],
        "num_vessels":    n,
        "num_berths":     m,
    })
    realized.eta = [float(eta[v]) for v in order]
    # time normalization must not depend on the (unknown) actual arrivals
    realized.time_horizon = instance.time_horizon
    realized.original_order = [int(v) for v in order]
    return realized


def realized_instance_text(realized):
    """
    Realized instance in the usual .txt format: vessels sorted by actual
    arrival, column 2 = actual arrival, column 3 (unused by the static readers)
    = announced ETA, last column = original vessel id (1-based).
    """
    lines = [str(realized.num_vessels)]
    for k in range(realized.num_vessels):
        lines.append(f"{k + 1} {realized.arrival_times[k]} {int(round(realized.eta[k]))} "
                     f"{list(realized.handling_times[k])} {realized.priorities[k]} "
                     f"{realized.original_order[k] + 1}")
    lines.append(str(realized.num_berths))
    return "\n".join(lines) + "\n"


def load_realized_instance(path):
    """Read a file written by realized_instance_text (ETA from column 3)."""
    instance = BAPInstance.from_file(str(path))
    rows = open(path).read().splitlines()[1:instance.num_vessels + 1]
    instance.eta = [float(r.split()[2]) for r in rows]
    instance.original_order = [int(r.split()[-1]) - 1 for r in rows]
    # same ETA-based horizon as realize_instance (arrivals of the base instance = ETAs)
    instance.time_horizon = float(max(instance.eta) + instance.max_handling_time)
    return instance


class UncertainBAPEnvironment(BAPEnvironment):
    """BAPEnvironment with uncertain arrival times (see module docstring)."""

    def __init__(self, *args, distribution="normal", beta=3.0, noise_seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        if distribution not in DISTRIBUTIONS:
            raise ValueError(f"unknown distribution '{distribution}'")
        self.distribution = distribution
        self.beta = beta
        self._rng = np.random.default_rng(noise_seed)

    def reset(self, instance=None):
        base = instance if instance is not None else next(self.load_instance(None))
        if getattr(base, "eta", None) is not None:
            # already realized (e.g. read with load_realized_instance)
            return super().reset(base)
        seed = getattr(base, "noise_seed", None)
        rng = np.random.default_rng(seed) if seed is not None else self._rng
        return super().reset(realize_instance(base, self.distribution, self.beta, rng))

    def skip_is_dominated(self):
        """As in BAPEnvironment, but the time to the next arrival is estimated from
        the ETAs, so the mask does not reveal when the next vessel actually arrives."""
        now = self.state.current_time
        next_time = min((max(self._eta_arr[v.id], now) for v in self.to_arrive_vessels),
                        default=float('inf'))
        for berth in range(self.instance.num_berths):
            if self.vessel_to_berth[berth]:
                next_time = min(next_time, self.vessel_to_berth[berth].end_time)
        if next_time == float('inf'):
            return True
        skip_waiting_cost = (next_time - now) * sum(v.priority for v in self.arrived_vessels)
        min_assignment_cost = min(
            (v.priority * v.handling_times[b]
             for v in self.arrived_vessels for b in range(self.instance.num_berths)
             if self.vessel_to_berth[b] is None and v.compatible[b]
             and (v.id, b) not in self.forbidden_edges_after_skip),
            default=float('inf'))
        if min_assignment_cost == float('inf'):
            return False
        return skip_waiting_cost >= min_assignment_cost
