"""IMPAC baseline: Iterative Model Partition and Resource Allocation Strategy Based on Genetic Algorithm.

Implements Algorithm 1 and Problems P4/P5 from:
C. Dong, S. Hu, X. Chen, and W. Wen, "Joint Optimization With DNN Partitioning
and Resource Allocation in Mobile Edge Computing" (IEEE).

In our MEC testbed, IMPAC receives the same slot inputs as FASRA (arriving
ServiceRequest objects, EdgeServer capacities/costs/cached configurations,
allocation levels, and LatencyCalculator):
- Selecting a cached configuration corresponds to choosing the DNN partitioning
  point s_k(e, t) (with None denoting local-only execution).
- Allocating (compute, bandwidth) corresponds to choosing theta_k under the
  edge server's capacity limits (Eqs. 10-12) and deadline constraint.
- Virtual delay queues Q_k(t) track time-average latency excess (Eq. 16), and
  the two-stage Genetic Algorithm minimizes the Lyapunov drift-plus-penalty
  objective P4/P5 (Eqs. 21-23).
"""

from __future__ import annotations

from math import isfinite
import random

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOption import (
    CandidateOption,
)
from Classes.RequestAndCommunicationClasses.LatencyCalculator import (
    LatencyCalculator,
)


class IMPACOptimizer:
    """Two-stage Lyapunov + Genetic Algorithm optimizer (IMPAC, Algorithm 1)."""

    def __init__(
        self,
        edge_server,
        allocation_levels,
        overhead=0.0,
        beta=10.0,
        delay_target=4.5,
        population_size=12,
        max_iterations=10,
        mutation_rate=0.15,
        random_seed=42,
    ):
        if edge_server is None:
            raise ValueError("edge_server must be provided.")
        if not allocation_levels:
            raise ValueError("allocation_levels cannot be empty.")
        if not isfinite(beta) or beta <= 0:
            raise ValueError("beta must be positive and finite.")
        if not isfinite(delay_target) or delay_target <= 0:
            raise ValueError("delay_target must be positive and finite.")
        if population_size < 4:
            raise ValueError("population_size must be at least 4.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        if not (0.0 <= mutation_rate <= 1.0):
            raise ValueError("mutation_rate must be in [0, 1].")

        self.edge_server = edge_server
        self.allocation_levels = [
            (float(comp), float(bw)) for comp, bw in allocation_levels
        ]
        self.overhead = float(overhead)
        self.beta = float(beta)
        self.delay_target = float(delay_target)
        self.population_size = int(population_size)
        self.max_iterations = int(max_iterations)
        self.mutation_rate = float(mutation_rate)
        self.rng = random.Random(int(random_seed))

        # Virtual delay queue Q_k(t) per service class (Eq. 16).
        self.delay_queues = {}
        self.last_diagnostics = {
            "generations_executed": 0,
            "best_p5_objective": 0.0,
            "delay_queues": {},
        }

    def _get_queue(self, class_id):
        return self.delay_queues.setdefault(class_id, 0.0)

    @staticmethod
    def _local_fallback_delay(request):
        # Local-only execution latency exceeds collaborative edge targets.
        return max(float(request.deadline) * 1.25, float(request.local_inference_time) + 0.5)

    def _build_request_options(self, requests):
        """Precompute deadline-feasible (cfg, compute, bandwidth) options per request."""
        cached = self.edge_server.get_all_cached_configurations()
        cap_f = float(self.edge_server.computation)
        cap_w = float(self.edge_server.bandwidth)
        c_f = float(self.edge_server.compute_cost)
        c_w = float(self.edge_server.bandwidth_cost)

        all_candidates = []
        per_request_configs = []

        for request in requests:
            eligible_configs = [
                cfg
                for cfg in cached
                if request.is_configuration_eligible(cfg)
            ]
            cfg_allocs = {}
            for cfg in eligible_configs:
                res_price = request.get_reservation_price(cfg.configuration_id)
                device_cost = float(request.device_costs[cfg.configuration_id])
                valid_allocs = []
                for comp, bw in self.allocation_levels:
                    if comp > cap_f or bw > cap_w:
                        continue
                    latency = LatencyCalculator.calculate_latency(
                        request=request,
                        configuration=cfg,
                        compute_allocation=comp,
                        bandwidth_allocation=bw,
                        overhead=self.overhead,
                    )
                    if latency > request.deadline:
                        continue
                    edge_cost = c_f * comp + c_w * bw
                    net_saving = res_price - edge_cost
                    if net_saving <= 0.0:
                        continue
                    option = CandidateOption(
                        request=request,
                        configuration=cfg,
                        compute_allocation=comp,
                        bandwidth_allocation=bw,
                        reward=net_saving,
                    )
                    all_candidates.append(option)
                    valid_allocs.append((comp, bw, latency, edge_cost, device_cost, net_saving, option))
                if valid_allocs:
                    cfg_allocs[cfg.configuration_id] = (cfg, valid_allocs)
            per_request_configs.append((request, cfg_allocs))

        return all_candidates, per_request_configs

    def _solve_resource_allocation(self, chromosome, per_request_configs):
        """Inner stage (Eq. 22): allocate (f, w) given fixed partition choices."""
        cap_f = float(self.edge_server.computation)
        cap_w = float(self.edge_server.bandwidth)
        rem_f = cap_f
        rem_w = cap_w

        # Evaluate best (f, w) per offloaded request and order by P5 improvement density.
        proposals = []
        for idx, (request, cfg_allocs) in enumerate(per_request_configs):
            cfg_id = chromosome[idx]
            if cfg_id is None or cfg_id not in cfg_allocs:
                continue
            q_k = self._get_queue(request.service_class_id)
            local_delay = self._local_fallback_delay(request)
            _, valid_allocs = cfg_allocs[cfg_id]

            best_entry = None
            best_score = float("-inf")
            for comp, bw, latency, edge_cost, device_cost, net_saving, option in valid_allocs:
                # Improvement in Problem P5 relative to local-only fallback.
                p5_gain = q_k * (local_delay - latency) + self.beta * net_saving
                if p5_gain <= 0.0:
                    continue
                norm_footprint = (comp / cap_f) + (bw / cap_w)
                density = p5_gain / max(norm_footprint, 1e-9)
                if density > best_score:
                    best_score = density
                    best_entry = (density, p5_gain, idx, comp, bw, latency, edge_cost + device_cost, option)
            if best_entry is not None:
                proposals.append(best_entry)

        proposals.sort(key=lambda item: (item[0], item[1]), reverse=True)

        chosen_by_idx = {}
        for _, _, idx, comp, bw, latency, total_cost, option in proposals:
            if comp <= rem_f and bw <= rem_w:
                rem_f -= comp
                rem_w -= bw
                chosen_by_idx[idx] = (latency, total_cost, option)

        # Evaluate full Problem P5 objective (Eq. 23) across all requests.
        p5_objective = 0.0
        selected_options = []
        realized_delays = []
        for idx, (request, _) in enumerate(per_request_configs):
            q_k = self._get_queue(request.service_class_id)
            if idx in chosen_by_idx:
                latency, total_cost, option = chosen_by_idx[idx]
                p5_objective += q_k * latency + self.beta * total_cost
                selected_options.append(option)
                realized_delays.append((request.service_class_id, latency))
            else:
                local_delay = self._local_fallback_delay(request)
                p5_objective += q_k * local_delay + self.beta * float(request.local_cost)
                realized_delays.append((request.service_class_id, local_delay))

        return p5_objective, selected_options, realized_delays

    def _init_population(self, per_request_configs):
        """Initialize GA chromosomes: high-accuracy, lightweight, balanced, local-only, random."""
        domains = []
        high_acc = []
        light = []
        balanced = []
        local_only = []

        for idx, (request, cfg_allocs) in enumerate(per_request_configs):
            choices = [None] + sorted(cfg_allocs.keys(), key=str)
            domains.append(choices)
            local_only.append(None)

            if not cfg_allocs:
                high_acc.append(None)
                light.append(None)
                balanced.append(None)
            else:
                cfgs = [cfg for cfg, _ in cfg_allocs.values()]
                best_acc_cfg = max(
                    cfgs,
                    key=lambda c: (c.accuracy, request.get_reservation_price(c.configuration_id)),
                ).configuration_id
                light_cfg = min(
                    cfgs,
                    key=lambda c: (c.computation, c.feature_map_size),
                ).configuration_id
                high_acc.append(best_acc_cfg)
                light.append(light_cfg)
                balanced.append(light_cfg if idx % 2 == 0 else best_acc_cfg)

        population = [high_acc, light, balanced, local_only]
        while len(population) < self.population_size:
            population.append([self.rng.choice(dom) for dom in domains])

        return population, domains

    def _tournament_select(self, evaluated):
        i1 = self.rng.randrange(len(evaluated))
        i2 = self.rng.randrange(len(evaluated))
        return evaluated[i1][1] if evaluated[i1][0] <= evaluated[i2][0] else evaluated[i2][1]

    def optimize(self, requests):
        """Run IMPAC Algorithm 1 for the current slot's requests."""
        requests = list(requests)
        if not requests:
            return [], [], 0.0

        all_candidates, per_request_configs = self._build_request_options(requests)
        if not any(cfg_allocs for _, cfg_allocs in per_request_configs):
            # All requests fall back to local execution; update delay queues.
            for request in requests:
                cid = request.service_class_id
                q_prev = self._get_queue(cid)
                self.delay_queues[cid] = max(
                    0.0, q_prev + self._local_fallback_delay(request) - self.delay_target
                )
            return all_candidates, [], 0.0

        population, domains = self._init_population(per_request_configs)
        n_req = len(per_request_configs)

        best_p5 = float("inf")
        best_selected = []
        best_delays = []
        prev_best_p5 = None
        generations = 0

        for gen in range(self.max_iterations):
            generations = gen + 1
            evaluated = []
            for chrom in population:
                p5_val, sel_opts, delays = self._solve_resource_allocation(
                    chrom, per_request_configs
                )
                evaluated.append((p5_val, chrom, sel_opts, delays))

            evaluated.sort(key=lambda item: item[0])
            gen_best_p5, _, gen_best_sel, gen_best_delays = evaluated[0]

            if gen_best_p5 < best_p5:
                best_p5 = gen_best_p5
                best_selected = gen_best_sel
                best_delays = gen_best_delays

            if prev_best_p5 is not None and abs(gen_best_p5 - prev_best_p5) <= 1e-9:
                break
            prev_best_p5 = gen_best_p5

            # Next generation: elitism (top 2) + single-point crossover + mutation.
            next_pop = [list(evaluated[0][1]), list(evaluated[1][1])]
            while len(next_pop) < self.population_size:
                p1 = self._tournament_select(evaluated)
                p2 = self._tournament_select(evaluated)
                if n_req > 1:
                    cut = self.rng.randint(1, n_req - 1)
                    child = list(p1[:cut]) + list(p2[cut:])
                else:
                    child = list(p1)
                for pos in range(n_req):
                    if len(domains[pos]) > 1 and self.rng.random() < self.mutation_rate:
                        child[pos] = self.rng.choice(domains[pos])
                next_pop.append(child)
            population = next_pop

        # Update virtual delay queues Q_k(t+1) according to Eq. (16).
        class_delays = {}
        for cid, delay in best_delays:
            class_delays.setdefault(cid, []).append(delay)
        for cid, dlist in class_delays.items():
            mean_delay = sum(dlist) / len(dlist)
            self.delay_queues[cid] = max(
                0.0, self._get_queue(cid) + mean_delay - self.delay_target
            )

        self.last_diagnostics = {
            "generations_executed": generations,
            "best_p5_objective": best_p5,
            "delay_queues": dict(self.delay_queues),
        }
        return all_candidates, best_selected, best_p5


class IMPACSelectionAdapter:
    """Fast-timescale selector adapter wrapping IMPAC for SimulationController."""

    def __init__(self, impac_optimizer: IMPACOptimizer):
        if impac_optimizer is None:
            raise ValueError("impac_optimizer is required.")
        self.impac_optimizer = impac_optimizer
        self.candidate_options = []
        self.selected_options = []
        self.lower_bound = 0.0
        self.upper_bound = None

    def optimize(self, requests):
        candidates, selected, _ = self.impac_optimizer.optimize(requests)
        self.candidate_options = list(candidates)
        self.selected_options = list(selected)
        objective = sum(float(opt.reward) for opt in self.selected_options)
        self.lower_bound = objective
        self.upper_bound = None
        return list(self.selected_options), self.lower_bound, self.upper_bound

    def get_candidate_options(self):
        return list(self.candidate_options)

    def get_selected_options(self):
        return list(self.selected_options)
