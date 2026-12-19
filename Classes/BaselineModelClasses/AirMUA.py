"""Single-server adaptation of AirMUA for dynamic user allocation (Cui et al., IEEE TMC 2026).

In the multi-server formulation (Algorithm 2 of AirMUA), each edge server s_j
allocates unallocated users in non-decreasing order of their Demand Dominance
Coefficient (Eq. 8) and selects the server minimizing unused resources mu_j(x^t)
(Eqs. 9-12). In our single-server MEC architecture (|S| = 1), AirMUA operates
on the single edge server by:
1. Evaluating each unallocated request's minimum-dominance feasible option
   against the server's remaining (compute, bandwidth) capacities;
2. Sorting unallocated requests in non-decreasing order of Demand Dominance
   Coefficient kappa_i^{t,*}; and
3. Iteratively allocating the lowest-dominance request and dynamically updating
   the dominance coefficients against remaining server resources until no more
   requests can be accommodated.
"""

from __future__ import annotations

from math import isfinite


class AirMUAAllocator:
    """Single-server online user allocator using AirMUA's Demand Dominance Coefficient."""

    def __init__(
        self,
        compute_capacity,
        bandwidth_capacity,
        compute_weight=0.5,
        bandwidth_weight=0.5,
    ):
        for name, value in (
            ("compute_capacity", compute_capacity),
            ("bandwidth_capacity", bandwidth_capacity),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        for name, weight in (
            ("compute_weight", compute_weight),
            ("bandwidth_weight", bandwidth_weight),
        ):
            if not isfinite(weight) or weight < 0:
                raise ValueError(f"{name} must be nonnegative and finite.")
        if compute_weight + bandwidth_weight <= 0:
            raise ValueError("Resource preference weights must sum to a positive value.")

        self.compute_capacity = float(compute_capacity)
        self.bandwidth_capacity = float(bandwidth_capacity)
        weight_sum = float(compute_weight) + float(bandwidth_weight)
        self.lambda_compute = float(compute_weight) / weight_sum
        self.lambda_bandwidth = float(bandwidth_weight) / weight_sum

        self.selected_options = []
        self.used_compute = 0.0
        self.used_bandwidth = 0.0
        self.unused_compute = self.compute_capacity
        self.unused_bandwidth = self.bandwidth_capacity
        self.weighted_unused_resource = (
            self.lambda_compute * self.unused_compute
            + self.lambda_bandwidth * self.unused_bandwidth
        )

    @staticmethod
    def _candidate_reward(candidate):
        value = getattr(candidate, "net_lyapunov_reward", None)
        if value is None:
            value = getattr(candidate, "reward", None)
        if value is None or not isfinite(value):
            raise ValueError("Each candidate must have a finite reward.")
        return float(value)

    @staticmethod
    def _request_id(candidate):
        request_id = getattr(candidate, "request_id", None)
        if request_id is None:
            request = getattr(candidate, "request", None)
            request_id = getattr(request, "request_id", None)
        if request_id is None:
            raise ValueError("Candidate must identify its request.")
        return request_id

    @staticmethod
    def demand_dominance_coefficient(
        compute_demand,
        bandwidth_demand,
        available_compute,
        available_bandwidth,
    ):
        """Compute kappa_i^{t,*} = max(f / tau_F, w / tau_W) (Eq. 8)."""
        if available_compute <= 0 or available_bandwidth <= 0:
            return float("inf")
        return max(
            float(compute_demand) / float(available_compute),
            float(bandwidth_demand) / float(available_bandwidth),
        )

    def allocate(self, candidates):
        """Allocate requests to the single edge server via dynamic dominance sorting."""
        self.selected_options = []
        self.used_compute = 0.0
        self.used_bandwidth = 0.0

        rem_f = self.compute_capacity
        rem_w = self.bandwidth_capacity

        # Group positive-reward candidate options by request_id.
        by_request = {}
        for candidate in candidates:
            req_id = self._request_id(candidate)
            comp = float(candidate.compute_allocation)
            bw = float(candidate.bandwidth_allocation)
            if not isfinite(comp) or not isfinite(bw) or comp < 0 or bw < 0:
                raise ValueError("Candidate allocations must be finite and nonnegative.")
            if self._candidate_reward(candidate) <= 0.0:
                continue
            by_request.setdefault(req_id, []).append(candidate)

        unallocated_ids = list(by_request.keys())
        while unallocated_ids and rem_f > 0.0 and rem_w > 0.0:
            scored = []
            for req_id in unallocated_ids:
                best_opt = None
                best_key = None
                for opt in by_request[req_id]:
                    comp = float(opt.compute_allocation)
                    bw = float(opt.bandwidth_allocation)
                    if comp > rem_f or bw > rem_w:
                        continue
                    kappa = self.demand_dominance_coefficient(comp, bw, rem_f, rem_w)
                    weighted_norm = (
                        self.lambda_compute * (comp / rem_f)
                        + self.lambda_bandwidth * (bw / rem_w)
                    )
                    reward = self._candidate_reward(opt)
                    # Minimize dominance coefficient first (minimum resources for max
                    # admission), then minimize weighted normalized resource footprint,
                    # breaking ties by higher FASRA reward.
                    opt_key = (kappa, weighted_norm, -reward)
                    if best_key is None or opt_key < best_key:
                        best_key = opt_key
                        best_opt = opt

                if best_opt is not None:
                    scored.append((best_key, req_id, best_opt))

            if not scored:
                break

            # Select the unallocated user with smallest demand dominance coefficient
            # (Algorithm 2 lines 9-14 adapted to m=1 server).
            scored.sort(key=lambda item: item[0])
            _, chosen_req_id, chosen_opt = scored[0]

            self.selected_options.append(chosen_opt)
            comp_used = float(chosen_opt.compute_allocation)
            bw_used = float(chosen_opt.bandwidth_allocation)
            self.used_compute += comp_used
            self.used_bandwidth += bw_used
            rem_f -= comp_used
            rem_w -= bw_used
            unallocated_ids.remove(chosen_req_id)

        self.unused_compute = rem_f
        self.unused_bandwidth = rem_w
        self.weighted_unused_resource = (
            self.lambda_compute * self.unused_compute
            + self.lambda_bandwidth * self.unused_bandwidth
        )
        return list(self.selected_options)

    def get_selected_options(self):
        return list(self.selected_options)

    def get_resource_summary(self):
        return {
            "used_compute": self.used_compute,
            "used_bandwidth": self.used_bandwidth,
            "unused_compute": self.unused_compute,
            "unused_bandwidth": self.unused_bandwidth,
            "weighted_unused_resource": self.weighted_unused_resource,
        }


class AirMUAFASRA:
    """FASRA-compatible selector adapter combining FASRA candidates with AirMUA."""

    def __init__(self, candidate_option_generator, airmua_allocator: AirMUAAllocator):
        if candidate_option_generator is None or airmua_allocator is None:
            raise ValueError("Candidate generator and AirMUA allocator are required.")
        self.candidate_option_generator = candidate_option_generator
        self.airmua_allocator = airmua_allocator
        self.candidate_options = []
        self.selected_options = []
        self.lower_bound = 0.0
        self.upper_bound = None

    def optimize(self, requests):
        self.candidate_options = self.candidate_option_generator.generate_options(requests)
        self.selected_options = self.airmua_allocator.allocate(self.candidate_options)
        objective = sum(float(option.reward) for option in self.selected_options)
        self.lower_bound = objective
        self.upper_bound = None
        return list(self.selected_options), self.lower_bound, self.upper_bound

    def get_candidate_options(self):
        return list(self.candidate_options)

    def get_selected_options(self):
        return list(self.selected_options)
