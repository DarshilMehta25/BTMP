"""Greedy feasible request/resource selection baseline (GRA).

Candidates are ranked by their Lyapunov reward (or ``net_lyapunov_reward``
when a caller supplies a pre-adjusted candidate). The algorithm enforces the
shared compute/bandwidth constraints and at most one option per request.
"""

from math import isfinite


class GreedyResourceAllocation:
    def __init__(self, compute_capacity, bandwidth_capacity):
        for name, value in (("compute_capacity", compute_capacity),
                            ("bandwidth_capacity", bandwidth_capacity)):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        self.compute_capacity = float(compute_capacity)
        self.bandwidth_capacity = float(bandwidth_capacity)
        self.selected_options = []
        self.used_compute = 0.0
        self.used_bandwidth = 0.0
        self.selected_request_ids = set()

    @staticmethod
    def _reward(candidate):
        value = getattr(candidate, "net_lyapunov_reward", None)
        if value is None:
            value = getattr(candidate, "reward", None)
        if value is None or not isfinite(value):
            raise ValueError("Each candidate must have a finite reward")
        return float(value)

    def sort_candidates(self, candidates):
        return sorted(candidates, key=self._reward, reverse=True)

    def allocate(self, candidates):
        """Greedily select positive-reward options within both capacities.

        The state is reset on every call, making the instance safe to reuse.
        Ties are deterministic with respect to input order.
        """
        self.selected_options = []
        self.used_compute = 0.0
        self.used_bandwidth = 0.0
        self.selected_request_ids = set()

        for candidate in self.sort_candidates(list(candidates)):
            request_id = getattr(candidate, "request_id", None)
            if request_id is None:
                request = getattr(candidate, "request", None)
                request_id = getattr(request, "request_id", None)
            if request_id is None:
                raise ValueError("Candidate must identify its request")
            if request_id in self.selected_request_ids:
                continue

            compute = float(getattr(candidate, "compute_allocation"))
            bandwidth = float(getattr(candidate, "bandwidth_allocation"))
            if (not isfinite(compute) or not isfinite(bandwidth)
                    or compute < 0 or bandwidth < 0):
                raise ValueError("Candidate resource allocations must be finite and nonnegative")
            if self._reward(candidate) <= 0:
                continue
            if self.used_compute + compute > self.compute_capacity:
                continue
            if self.used_bandwidth + bandwidth > self.bandwidth_capacity:
                continue

            self.selected_options.append(candidate)
            self.selected_request_ids.add(request_id)
            self.used_compute += compute
            self.used_bandwidth += bandwidth

        return list(self.selected_options)

    def get_selected_options(self):
        return list(self.selected_options)
