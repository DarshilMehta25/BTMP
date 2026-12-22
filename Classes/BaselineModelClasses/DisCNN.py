"""DisCNN baseline framework: SRA, SUM, and MUMS.

Implements the three-stage Stackelberg-game collaborative CNN inference
framework (Li et al., IEEE TMC 2026):
1. Algorithm 1: Server Resource Allocation (SRA)
2. Algorithm 2: Singleton Utility Maximization (SUM)
3. Algorithm 3: Model Utility Maximization Selection (MUMS)
"""

from __future__ import annotations

from math import isfinite

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOption import (
    CandidateOption,
)
from Classes.RequestAndCommunicationClasses.LatencyCalculator import (
    LatencyCalculator,
)
from Classes.RequestAndCommunicationClasses.ServiceRequest import (
    ServiceRequest,
)


class SRA:
    """Algorithm 1: Server Resource Allocation (SRA)."""

    def __init__(
        self,
        compute_capacity,
        bandwidth_capacity,
        compute_cost=0.01,
        bandwidth_cost=0.01,
        allocation_levels=None,
        granularity=0.1,
        overhead=0.0,
    ):
        if not isfinite(compute_capacity) or compute_capacity <= 0:
            raise ValueError("compute_capacity must be positive and finite.")
        if not isfinite(bandwidth_capacity) or bandwidth_capacity <= 0:
            raise ValueError("bandwidth_capacity must be positive and finite.")
        if not isfinite(compute_cost) or compute_cost < 0:
            raise ValueError("compute_cost must be nonnegative and finite.")
        if not isfinite(bandwidth_cost) or bandwidth_cost < 0:
            raise ValueError("bandwidth_cost must be nonnegative and finite.")
        if not isfinite(granularity) or not (0 < granularity <= 1.0):
            raise ValueError("granularity must be in (0, 1].")
        if not isfinite(overhead) or overhead < 0:
            raise ValueError("overhead must be nonnegative and finite.")

        self.compute_capacity = float(compute_capacity)
        self.bandwidth_capacity = float(bandwidth_capacity)
        self.compute_cost = float(compute_cost)
        self.bandwidth_cost = float(bandwidth_cost)
        self.granularity = float(granularity)
        self.overhead = float(overhead)

        if allocation_levels is not None:
            levels = []
            seen = set()
            for comp, bw in allocation_levels:
                comp_f, bw_f = float(comp), float(bw)
                if comp_f <= 0 or bw_f <= 0:
                    raise ValueError("Allocation levels must be positive.")
                pair = (comp_f, bw_f)
                if pair not in seen:
                    levels.append(pair)
                    seen.add(pair)
            if not levels:
                raise ValueError("allocation_levels cannot be empty.")
            self.allocation_levels = levels
        else:
            steps = max(1, int(round(1.0 / self.granularity)))
            ratios = [min(1.0, idx * self.granularity) for idx in range(1, steps + 1)]
            self.allocation_levels = [
                (r_f * self.compute_capacity, r_w * self.bandwidth_capacity)
                for r_f in ratios
                for r_w in ratios
            ]

    def allocate(
        self,
        offloading_requests,
        cached_configurations,
        available_compute=None,
        available_bandwidth=None,
    ):
        """Allocate compute and bandwidth to a fixed ordered offloading set."""
        rem_f = (
            self.compute_capacity
            if available_compute is None
            else float(available_compute)
        )
        rem_w = (
            self.bandwidth_capacity
            if available_bandwidth is None
            else float(available_bandwidth)
        )

        total_utility = 0.0
        selected_options = []
        cached_list = list(cached_configurations)

        for request in offloading_requests:
            eligible_configs = [
                cfg
                for cfg in cached_list
                if request.is_configuration_eligible(cfg)
            ]
            if not eligible_configs:
                continue

            best_pi = float("-inf")
            best_choice = None
            best_key = None

            for cfg in eligible_configs:
                reservation_price = request.get_reservation_price(cfg.configuration_id)
                for f_alloc, w_alloc in self.allocation_levels:
                    if f_alloc > rem_f or w_alloc > rem_w:
                        continue
                    latency = LatencyCalculator.calculate_latency(
                        request=request,
                        configuration=cfg,
                        compute_allocation=f_alloc,
                        bandwidth_allocation=w_alloc,
                        overhead=self.overhead,
                    )
                    if latency > request.deadline:
                        continue

                    utility = (
                        reservation_price
                        - self.compute_cost * f_alloc
                        - self.bandwidth_cost * w_alloc
                    )
                    if utility <= 0.0:
                        continue

                    # Maximize provider utility; break ties by lower resource usage,
                    # then lower latency.
                    sort_key = (utility, -(f_alloc + w_alloc), -latency)
                    if best_key is None or sort_key > best_key:
                        best_key = sort_key
                        best_pi = utility
                        best_choice = (cfg, f_alloc, w_alloc)

            if best_choice is not None:
                cfg_best, f_best, w_best = best_choice
                rem_f -= f_best
                rem_w -= w_best
                weight = float(getattr(request, "utility_weight", 1.0))
                total_utility += best_pi * weight
                selected_options.append(
                    CandidateOption(
                        request=request,
                        configuration=cfg_best,
                        compute_allocation=f_best,
                        bandwidth_allocation=w_best,
                        reward=best_pi,
                    )
                )

        return total_utility, selected_options


class SUM:
    """Algorithm 2: Singleton Utility Maximization (SUM)."""

    def __init__(self, sra: SRA):
        if sra is None:
            raise ValueError("SRA instance is required.")
        self.sra = sra
        self.last_candidate_options = []

    def select_offloaders(
        self,
        requests,
        cached_configurations,
        compute_capacity=None,
        bandwidth_capacity=None,
    ):
        """Greedily select offloading requests by utility-to-resource ratio."""
        total_f = (
            self.sra.compute_capacity
            if compute_capacity is None
            else float(compute_capacity)
        )
        total_w = (
            self.sra.bandwidth_capacity
            if bandwidth_capacity is None
            else float(bandwidth_capacity)
        )
        cached_list = list(cached_configurations)

        potential = [
            req
            for req in requests
            if any(
                req.is_configuration_eligible(cfg)
                for cfg in cached_list
            )
        ]

        selected_requests = []
        current_utility = 0.0
        current_options = []
        singleton_options = []

        # Precompute singleton evaluations as in Algorithm 2 line 4.
        singleton_scores = {}
        for req in potential:
            u_single, opts_single = self.sra.allocate(
                [req],
                cached_list,
                available_compute=total_f,
                available_bandwidth=total_w,
            )
            if opts_single and u_single > 0.0:
                opt = opts_single[0]
                singleton_options.append(opt)
                denom = opt.compute_allocation + opt.bandwidth_allocation
                ratio = u_single / denom if denom > 0.0 else 0.0
                singleton_scores[req.request_id] = (ratio, u_single, req)

        self.last_candidate_options = singleton_options

        # Order by utility-to-total-resource ratio descending (Algorithm 2 line 5)
        # and add greedily if total utility strictly improves (line 6).
        ordered_candidates = sorted(
            singleton_scores.values(),
            key=lambda item: (item[0], item[1]),
            reverse=True,
        )

        for _, _, cand_req in ordered_candidates:
            cand_utility, cand_options = self.sra.allocate(
                selected_requests + [cand_req],
                cached_list,
                available_compute=total_f,
                available_bandwidth=total_w,
            )
            if cand_utility > current_utility:
                selected_requests.append(cand_req)
                current_utility = cand_utility
                current_options = cand_options

        return current_utility, selected_requests, current_options


class MUMS:
    """Algorithm 3: Model Utility Maximization Selection (MUMS)."""

    def __init__(self, sum_optimizer: SUM, cache_capacity: float, one_per_class: bool = True):
        if sum_optimizer is None:
            raise ValueError("SUM optimizer is required.")
        if not isfinite(cache_capacity) or cache_capacity <= 0:
            raise ValueError("cache_capacity must be positive and finite.")
        self.sum_optimizer = sum_optimizer
        self.cache_capacity = float(cache_capacity)
        self.one_per_class = bool(one_per_class)

    def select_models(
        self,
        configurations,
        representative_requests,
        capacity=None,
        compute_capacity=None,
        bandwidth_capacity=None,
    ):
        """Greedily cache configurations maximizing singleton-SUM utility per MB."""
        limit = self.cache_capacity if capacity is None else float(capacity)
        reqs = list(representative_requests)
        candidates = [
            cfg for cfg in configurations if float(cfg.storage) <= limit
        ]

        scored = []
        for cfg in candidates:
            storage = float(cfg.storage)
            if storage <= 0.0:
                continue
            model_utility, _, _ = self.sum_optimizer.select_offloaders(
                reqs,
                [cfg],
                compute_capacity=compute_capacity,
                bandwidth_capacity=bandwidth_capacity,
            )
            density = model_utility / storage
            scored.append((density, model_utility, cfg))

        scored.sort(
            key=lambda item: (item[0], item[1], str(item[2].configuration_id)),
            reverse=True,
        )

        selected_configs = []
        selected_classes = set()
        used_storage = 0.0
        for density, model_utility, cfg in scored:
            if model_utility <= 0.0:
                continue
            class_id = getattr(cfg, "service_class_id", None)
            if self.one_per_class and class_id in selected_classes:
                continue
            size = float(cfg.storage)
            if used_storage + size <= limit:
                selected_configs.append(cfg)
                if class_id is not None:
                    selected_classes.add(class_id)
                used_storage += size

        final_utility, final_offloaders, _ = self.sum_optimizer.select_offloaders(
            reqs,
            selected_configs,
            compute_capacity=compute_capacity,
            bandwidth_capacity=bandwidth_capacity,
        )
        return selected_configs, final_offloaders, final_utility


class DisCNNCachePolicy:
    """Epoch-level cache policy adapter wrapping MUMS for SimulationController."""

    def __init__(
        self,
        mums: MUMS,
        service_classes,
        devices,
        local_costs,
        device_costs,
        accuracy_ranges,
        deadline_ranges,
        spectral_efficiency_range,
        arrival_rates,
        demand_predictor=None,
        epoch_length=20,
    ):
        self.mums = mums
        self.service_classes = list(service_classes)
        self.devices = list(devices)
        self.local_costs = dict(local_costs)
        self.device_costs = dict(device_costs)
        self.accuracy_ranges = dict(accuracy_ranges)
        self.deadline_ranges = dict(deadline_ranges)
        self.spectral_efficiency_range = tuple(spectral_efficiency_range)
        self.arrival_rates = dict(arrival_rates)
        self.demand_predictor = demand_predictor
        self.epoch_length = int(epoch_length)
        self.access_counts = {}

    def record_access(self, configuration_id, current_slot=None):
        self.access_counts[configuration_id] = (
            self.access_counts.get(configuration_id, 0) + 1
        )

    def _build_representative_requests(self, configurations):
        """Construct representative epoch workload weighted by predicted demand."""
        devices_by_class = {}
        for dev in self.devices:
            devices_by_class.setdefault(dev.service_class_id, []).append(dev)

        configs_by_class = {}
        for cfg in configurations:
            configs_by_class.setdefault(cfg.service_class_id, []).append(cfg)

        eta_mid = 0.5 * (
            self.spectral_efficiency_range[0] + self.spectral_efficiency_range[1]
        )

        rep_requests = []
        req_id = 0
        for sc in self.service_classes:
            cid = sc.service_class_id
            if (
                self.demand_predictor is not None
                and cid in self.demand_predictor.arrival_history
            ):
                predicted = float(self.demand_predictor.predict_class_demand(cid))
                expected_arrivals = max(0.05, predicted)
            else:
                expected_arrivals = self.arrival_rates[cid] * self.epoch_length

            class_devices = devices_by_class.get(cid, [])
            if not class_devices:
                continue

            acc_min, acc_max = self.accuracy_ranges[cid]
            dl_min, dl_max = self.deadline_ranges[cid]
            dl_mid = 0.5 * (dl_min + dl_max)

            # Partition accuracy span across the class's ordered configurations so
            # both light and high-accuracy variants receive accurate marginal demand.
            ordered_cfgs = sorted(
                configs_by_class.get(cid, []),
                key=lambda c: float(c.accuracy),
            )
            tiers = []
            prev_acc = acc_min
            for cfg in ordered_cfgs:
                upper = min(acc_max, float(cfg.accuracy))
                if upper > prev_acc:
                    share = (upper - prev_acc) / max(1e-9, acc_max - acc_min)
                    tiers.append((0.5 * (prev_acc + upper), share))
                    prev_acc = upper
            if not tiers:
                tiers = [(0.5 * (acc_min + acc_max), 1.0)]

            avg_local_time = sum(d.local_inference_time for d in class_devices) / len(class_devices)
            avg_local_cost = sum(self.local_costs[d.device_id] for d in class_devices) / len(class_devices)
            avg_device_costs = {}
            for cfg in ordered_cfgs:
                cfg_costs = [
                    self.device_costs[d.device_id][cfg.configuration_id]
                    for d in class_devices
                    if cfg.configuration_id in self.device_costs.get(d.device_id, {})
                ]
                if cfg_costs:
                    avg_device_costs[cfg.configuration_id] = sum(cfg_costs) / len(cfg_costs)

            for req_acc, tier_share in tiers:
                req_id += 1
                req = ServiceRequest(
                    request_id=f"mums_rep_{req_id}",
                    service_class_id=cid,
                    minimum_accuracy=req_acc,
                    deadline=dl_mid,
                    spectral_efficiency=eta_mid,
                    local_inference_time=avg_local_time,
                    local_cost=avg_local_cost,
                    device_costs=avg_device_costs,
                    model_id=getattr(sc, "model_id", None),
                    model_name=getattr(sc, "model_name", None),
                )
                req.utility_weight = expected_arrivals * tier_share
                rep_requests.append(req)

        return rep_requests

    def select_placement(self, configurations, capacity=None):
        """Select cache placement for the epoch using Algorithm 3 (MUMS)."""
        rep_requests = self._build_representative_requests(configurations)
        selected_configs, _, _ = self.mums.select_models(
            configurations=configurations,
            representative_requests=rep_requests,
            capacity=capacity,
        )
        return selected_configs


class DisCNNSelectionAdapter:
    """Fast-timescale selector adapter wrapping SUM + SRA for SimulationController."""

    def __init__(self, edge_server, sum_optimizer: SUM):
        if edge_server is None or sum_optimizer is None:
            raise ValueError("edge_server and sum_optimizer are required.")
        self.edge_server = edge_server
        self.sum_optimizer = sum_optimizer
        self.candidate_options = []
        self.selected_options = []
        self.lower_bound = 0.0
        self.upper_bound = None

    def optimize(self, requests):
        cached = self.edge_server.get_all_cached_configurations()
        total_utility, _, selected_options = self.sum_optimizer.select_offloaders(
            requests=requests,
            cached_configurations=cached,
            compute_capacity=self.edge_server.computation,
            bandwidth_capacity=self.edge_server.bandwidth,
        )
        self.candidate_options = list(self.sum_optimizer.last_candidate_options)
        self.selected_options = list(selected_options)
        self.lower_bound = total_utility
        self.upper_bound = None
        return list(self.selected_options), self.lower_bound, self.upper_bound

    def get_candidate_options(self):
        return list(self.candidate_options)

    def get_selected_options(self):
        return list(self.selected_options)
