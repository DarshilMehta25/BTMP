"""Single-server adaptation of AirMUA for dynamic user allocation (Cui et al., IEEE TMC 2026).

In the multi-server formulation (Algorithm 2 of AirMUA), each edge server s_j
allocates unallocated users in non-decreasing order of their Demand Dominance
Coefficient (Eq. 8) and selects the server minimizing unused resources mu_j(x^t)
(Eqs. 9-12). In our single-server MEC architecture (|S| = 1), AirMUA operates
directly on the single edge server without FASRA, Lyapunov V, or virtual
fairness queues by:
1. Constructing deadline- and accuracy-feasible options from the edge server's
   currently deployed (cached) configurations and allocation levels;
2. Evaluating each unallocated request's minimum-dominance feasible option
   against the server's remaining (compute, bandwidth) capacities;
3. Sorting unallocated requests in non-decreasing order of Demand Dominance
   Coefficient kappa_i^{t,*}; and
4. Iteratively allocating the lowest-dominance request and dynamically updating
   the dominance coefficients against remaining server resources until no more
   requests can be accommodated.
"""

from __future__ import annotations

from math import isfinite

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOption import (
    CandidateOption,
)
from Classes.RequestAndCommunicationClasses.LatencyCalculator import (
    LatencyCalculator,
)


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
    def _candidate_profit(candidate):
        value = getattr(candidate, "reward", None)
        if value is None or not isfinite(value):
            raise ValueError("Each candidate must have a finite profit/reward.")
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

        # Group positive-profit candidate options by request_id.
        by_request = {}
        for candidate in candidates:
            req_id = self._request_id(candidate)
            comp = float(candidate.compute_allocation)
            bw = float(candidate.bandwidth_allocation)
            if not isfinite(comp) or not isfinite(bw) or comp < 0 or bw < 0:
                raise ValueError("Candidate allocations must be finite and nonnegative.")
            if self._candidate_profit(candidate) <= 0.0:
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
                    profit = self._candidate_profit(opt)
                    # Minimize dominance coefficient first (minimum resources for max
                    # user admission), then minimize weighted normalized resource footprint,
                    # breaking ties by higher net profit.
                    opt_key = (kappa, weighted_norm, -profit)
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


class AirMUASelectionAdapter:
    """Standalone AirMUA fast-timescale selector without FASRA or fairness queues."""

    def __init__(
        self,
        edge_server,
        airmua_allocator: AirMUAAllocator,
        allocation_levels,
        overhead=0.0,
    ):
        if edge_server is None or airmua_allocator is None:
            raise ValueError("edge_server and AirMUA allocator are required.")
        if not allocation_levels:
            raise ValueError("allocation_levels cannot be empty.")
        self.edge_server = edge_server
        self.airmua_allocator = airmua_allocator
        self.allocation_levels = [
            (float(comp), float(bw)) for comp, bw in allocation_levels
        ]
        self.overhead = float(overhead)
        self.candidate_options = []
        self.selected_options = []
        self.lower_bound = 0.0
        self.upper_bound = None

    def _build_candidates(self, requests):
        cached = self.edge_server.get_all_cached_configurations()
        candidates = []
        for request in requests:
            eligible_configs = [
                cfg
                for cfg in cached
                if request.is_configuration_eligible(cfg)
            ]
            for cfg in eligible_configs:
                reservation_price = request.get_reservation_price(cfg.configuration_id)
                for compute, bandwidth in self.allocation_levels:
                    if (
                        compute > self.edge_server.computation
                        or bandwidth > self.edge_server.bandwidth
                    ):
                        continue
                    latency = LatencyCalculator.calculate_latency(
                        request=request,
                        configuration=cfg,
                        compute_allocation=compute,
                        bandwidth_allocation=bandwidth,
                        overhead=self.overhead,
                    )
                    if latency > request.deadline:
                        continue
                    resource_cost = (
                        self.edge_server.compute_cost * compute
                        + self.edge_server.bandwidth_cost * bandwidth
                    )
                    net_profit = reservation_price - resource_cost
                    if net_profit <= 0.0:
                        continue
                    candidates.append(
                        CandidateOption(
                            request=request,
                            configuration=cfg,
                            compute_allocation=compute,
                            bandwidth_allocation=bandwidth,
                            reward=net_profit,
                        )
                    )
        return candidates

    def optimize(self, requests):
        self.candidate_options = self._build_candidates(requests)
        self.selected_options = self.airmua_allocator.allocate(self.candidate_options)
        objective = sum(float(option.reward) for option in self.selected_options)
        self.lower_bound = objective
        self.upper_bound = None
        return list(self.selected_options), self.lower_bound, self.upper_bound

    def get_candidate_options(self):
        return list(self.candidate_options)

    def get_selected_options(self):
        return list(self.selected_options)
