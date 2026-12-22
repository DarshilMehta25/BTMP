"""RAPTOR baseline: Rate-Adaptive Pricing and Optimal Resource Allocation (SGP).

Implements Algorithm 1 (Stackelberg Gradient Play with log-barrier functions
and Implicit Function Theorem total gradient) from:
F. Tutuncuoglu and G. Dan, "RAPTOR: Rate-Adaptive Pricing and Optimal Resource
Allocation in Serverless Edge Computing," IEEE Transactions on Networking,
Vol. 34, 2026.

In our MEC testbed, RAPTOR receives the same slot inputs as FASRA (arriving
ServiceRequest objects, EdgeServer capacities/costs/cached configurations,
allocation levels, and LatencyCalculator) without fairness queues or Lyapunov V:
- Each feasible request acts as a follower choosing an offloading rate lambda_i
  under its latency constraint tau_i(lambda_i, alpha_i * mu_i) <= tau_bar_i.
- The edge operator acts as leader setting compute shares alpha_i (sum <= 1)
  and pay-as-you-go prices (pi^c, pi^r) to maximize revenue R(lambda, rho).
- Stackelberg Gradient Play (SGP, Eqs. 17-30) computes the Differential
  Stackelberg Equilibrium (DSE), which is then mapped to feasible discrete
  (configuration, compute, bandwidth) allocations on the edge server.
"""

from __future__ import annotations

from math import isfinite, log

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOption import (
    CandidateOption,
)
from Classes.RequestAndCommunicationClasses.LatencyCalculator import (
    LatencyCalculator,
)


class RAPTOROptimizer:
    """Stackelberg Gradient Play (SGP) optimizer (RAPTOR, Algorithm 1)."""

    def __init__(
        self,
        edge_server,
        allocation_levels,
        overhead=0.0,
        gamma=20.0,
        eta_rho=0.05,
        varsigma=1.0,
        max_iterations=30,
    ):
        if edge_server is None:
            raise ValueError("edge_server must be provided.")
        if not allocation_levels:
            raise ValueError("allocation_levels cannot be empty.")
        if not isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma must be positive and finite.")
        if not isfinite(eta_rho) or eta_rho <= 0:
            raise ValueError("eta_rho must be positive and finite.")
        if not isfinite(varsigma) or varsigma <= 0:
            raise ValueError("varsigma must be positive and finite.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        self.edge_server = edge_server
        self.allocation_levels = [
            (float(comp), float(bw)) for comp, bw in allocation_levels
        ]
        self.overhead = float(overhead)
        self.gamma = float(gamma)
        self.eta_rho = float(eta_rho)
        self.varsigma = float(varsigma)
        self.max_iterations = int(max_iterations)

        self.last_diagnostics = {
            "iterations_executed": 0,
            "pi_c": 0.0,
            "pi_r": 0.0,
            "active_followers": 0,
        }

    def _build_candidates(self, requests):
        cached = self.edge_server.get_all_cached_configurations()
        cap_f = float(self.edge_server.computation)
        cap_w = float(self.edge_server.bandwidth)
        c_f = float(self.edge_server.compute_cost)
        c_w = float(self.edge_server.bandwidth_cost)

        all_candidates = []
        per_request_options = []

        for request in requests:
            eligible_configs = [
                cfg
                for cfg in cached
                if request.is_configuration_eligible(cfg)
            ]
            req_options = []
            for cfg in eligible_configs:
                res_price = request.get_reservation_price(cfg.configuration_id)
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
                    resource_cost = c_f * comp + c_w * bw
                    net_profit = res_price - resource_cost
                    if net_profit <= 0.0:
                        continue
                    option = CandidateOption(
                        request=request,
                        configuration=cfg,
                        compute_allocation=comp,
                        bandwidth_allocation=bw,
                        reward=net_profit,
                    )
                    all_candidates.append(option)
                    req_options.append((cfg, comp, bw, latency, res_price, net_profit, option))
            if req_options:
                per_request_options.append((request, req_options))

        return all_candidates, per_request_options

    def _run_sgp(self, follower_specs):
        """Execute Algorithm 1 (SGP) over the strictly feasible follower set."""
        n = len(follower_specs)
        if n == 0:
            return [], 0.0, 0.0, 0

        # follower_specs: list of (mu_i, tau_bar_i, alpha_min_i, v_i)
        alpha_mins = [spec[2] for spec in follower_specs]
        sum_min = sum(alpha_mins)
        slack = max(1e-4, 0.96 - sum_min)
        # Initialize alpha strictly inside open simplex sum(alpha) < 1 and alpha_i > alpha_min_i.
        alphas = [a_min + slack / (2.0 * n) for a_min in alpha_mins]

        v_max = max(spec[3] for spec in follower_specs)
        pi_c_max = max(1.0, v_max)
        pi_r_max = max(1.0, v_max)
        pi_c = 0.25 * pi_c_max
        pi_r = 0.25 * pi_r_max

        # Initialize lambda strictly inside (0, alpha_i * mu_i - 1 / tau_bar_i).
        lambdas = []
        for idx, (mu_i, tau_bar_i, _, _) in enumerate(follower_specs):
            lam_max = alphas[idx] * mu_i - 1.0 / tau_bar_i
            lambdas.append(max(1e-4, 0.45 * lam_max))

        gamma = self.gamma
        iters_done = 0

        for step in range(self.max_iterations):
            iters_done = step + 1
            sum_alpha = sum(alphas)
            cap_slack = max(1e-6, 1.0 - sum_alpha)

            grad_lambda_ku = [0.0] * n
            hess_lambda_ku = [0.0] * n
            grad_alpha_kr = [0.0] * n
            grad_pic_kr = -gamma * sum(lambdas[i] * alphas[i] for i in range(n))
            grad_pir_kr = -gamma * sum(lambdas)

            # Price barrier gradients (Phi^O).
            grad_pic_kr += -1.0 / pi_c + 1.0 / max(1e-6, pi_c_max - pi_c)
            grad_pir_kr += -1.0 / pi_r + 1.0 / max(1e-6, pi_r_max - pi_r)

            ift_alpha = [0.0] * n
            ift_pic = 0.0
            ift_pir = 0.0

            for i, (mu_i, tau_bar_i, alpha_min_i, v_i) in enumerate(follower_specs):
                lam_i = lambdas[i]
                alpha_i = alphas[i]
                s_i = alpha_i * mu_i - lam_i
                tau_i = 1.0 / s_i
                d_tau = 1.0 / (s_i * s_i)
                dd_tau = 2.0 / (s_i * s_i * s_i)
                delay_slack = max(1e-6, tau_bar_i - tau_i)

                price_i = alpha_i * pi_c + pi_r

                # Follower first & second derivatives (Eqs. 17, 26).
                g_lam = (
                    -gamma * (v_i / (1.0 + lam_i) - price_i)
                    + d_tau / delay_slack
                    - 1.0 / lam_i
                )
                h_lam = (
                    gamma * v_i / ((1.0 + lam_i) ** 2)
                    + dd_tau / delay_slack
                    + (d_tau * d_tau) / (delay_slack * delay_slack)
                    + 1.0 / (lam_i * lam_i)
                )
                grad_lambda_ku[i] = g_lam
                hess_lambda_ku[i] = max(1e-9, h_lam)

                # Operator gradient w.r.t. alpha_i (Eq. 20).
                grad_alpha_kr[i] = (
                    -gamma * lam_i * pi_c
                    + 1.0 / cap_slack
                    - 1.0 / max(1e-6, alpha_i - alpha_min_i)
                )

                # IFT coupling: w_i = (d K^R / d lambda_i) / H_i (Eq. 28).
                d_kr_d_lam = -gamma * price_i
                w_i = d_kr_d_lam / hess_lambda_ku[i]

                denom_mix = tau_bar_i * s_i * s_i - s_i
                if abs(denom_mix) < 1e-8:
                    denom_mix = 1e-8 if denom_mix >= 0 else -1e-8
                d2_ku_alpha_lam = gamma * pi_c - mu_i * (2.0 * tau_bar_i * s_i - 1.0) / (denom_mix * denom_mix)
                d2_ku_pic_lam = gamma * alpha_i
                d2_ku_pir_lam = gamma

                ift_alpha[i] = grad_alpha_kr[i] - d2_ku_alpha_lam * w_i
                ift_pic += d2_ku_pic_lam * w_i
                ift_pir += d2_ku_pir_lam * w_i

            total_grad_pic = grad_pic_kr - ift_pic
            total_grad_pir = grad_pir_kr - ift_pir

            # Normalize step size if gradients are large (log-barrier damping) and
            # backtrack until the open feasible set is preserved.
            grad_norm = max(
                1.0,
                max((abs(g) for g in ift_alpha), default=0.0),
                abs(total_grad_pic),
                abs(total_grad_pir),
                max((abs(g) for g in grad_lambda_ku), default=0.0),
            )
            step_size = min(self.eta_rho, 0.25 / grad_norm)

            accepted = False
            for _ in range(12):
                cand_alphas = [alphas[i] - step_size * ift_alpha[i] for i in range(n)]
                cand_pic = pi_c - step_size * total_grad_pic
                cand_pir = pi_r - step_size * total_grad_pir
                cand_lambdas = [
                    lambdas[i] - self.varsigma * step_size * grad_lambda_ku[i]
                    for i in range(n)
                ]

                if not (1e-4 < cand_pic < pi_c_max - 1e-4 and 1e-4 < cand_pir < pi_r_max - 1e-4):
                    step_size *= 0.5
                    continue
                if sum(cand_alphas) >= 1.0 - 1e-4:
                    step_size *= 0.5
                    continue
                feasible = True
                for i, (mu_i, tau_bar_i, alpha_min_i, _) in enumerate(follower_specs):
                    if cand_alphas[i] <= alpha_min_i + 1e-4:
                        feasible = False
                        break
                    lam_upper = cand_alphas[i] * mu_i - 1.0 / tau_bar_i
                    if not (1e-4 < cand_lambdas[i] < lam_upper - 1e-4):
                        feasible = False
                        break
                if feasible:
                    max_delta = max(
                        max(abs(cand_alphas[i] - alphas[i]) for i in range(n)),
                        max(abs(cand_lambdas[i] - lambdas[i]) for i in range(n)),
                        abs(cand_pic - pi_c),
                        abs(cand_pir - pi_r),
                    )
                    alphas, lambdas, pi_c, pi_r = cand_alphas, cand_lambdas, cand_pic, cand_pir
                    accepted = True
                    if max_delta < 1e-5:
                        return list(zip(alphas, lambdas)), pi_c, pi_r, iters_done
                    break
                step_size *= 0.5

            if not accepted:
                break

        return list(zip(alphas, lambdas)), pi_c, pi_r, iters_done

    def optimize(self, requests):
        """Run RAPTOR SGP and map equilibrium allocations to feasible slot options."""
        requests = list(requests)
        if not requests:
            return [], [], 0.0

        all_candidates, per_request_options = self._build_candidates(requests)
        if not per_request_options:
            return all_candidates, [], 0.0

        cap_f = float(self.edge_server.computation)
        cap_w = float(self.edge_server.bandwidth)
        median_bw = sorted(bw for _, bw in self.allocation_levels)[len(self.allocation_levels) // 2]

        # Build follower model parameters for each feasible request.
        candidate_followers = []
        for request, req_options in per_request_options:
            # Pick representative configuration with highest valuation / reservation price.
            rep_cfg, _, _, _, rep_res_price, _, _ = max(
                req_options,
                key=lambda item: (item[4], -item[0].computation),
            )
            mu_i = cap_f / max(1e-6, float(rep_cfg.computation))
            t_base = (
                float(request.local_inference_time)
                + float(rep_cfg.feature_map_size) / (float(request.spectral_efficiency) * median_bw)
                + self.overhead
            )
            tau_bar_i = max(0.05, float(request.deadline) - t_base)
            alpha_min_i = min(0.95, 1.0 / (mu_i * tau_bar_i))
            v_i = max(0.5, float(rep_res_price))
            candidate_followers.append((request, req_options, mu_i, tau_bar_i, alpha_min_i, v_i))

        # Ensure strict interior feasibility sum(alpha_min_i) < 0.90 by prioritizing
        # highest value-per-minimum-resource requests when overloaded.
        candidate_followers.sort(key=lambda item: item[5] / max(1e-6, item[4]), reverse=True)
        active_followers = []
        sum_alpha_min = 0.0
        for item in candidate_followers:
            if sum_alpha_min + item[4] < 0.90:
                active_followers.append(item)
                sum_alpha_min += item[4]

        sgp_specs = [(item[2], item[3], item[4], item[5]) for item in active_followers]
        sgp_solution, pi_c, pi_r, iters_done = self._run_sgp(sgp_specs)

        # Rank active followers by SGP operator revenue contribution descending.
        ranked = []
        for item, (alpha_i, lam_i) in zip(active_followers, sgp_solution):
            request, req_options, _, _, _, v_i = item
            price_i = alpha_i * pi_c + pi_r
            utility_i = v_i * log(1.0 + lam_i) - lam_i * price_i
            if lam_i <= 1e-4 or utility_i <= 0.0:
                continue
            rev_i = lam_i * price_i
            ranked.append((rev_i, alpha_i * cap_f, request, req_options))

        ranked.sort(key=lambda item: item[0], reverse=True)

        rem_f = cap_f
        rem_w = cap_w
        selected_options = []
        selected_ids = set()

        for _, f_target, request, req_options in ranked:
            feasible = [
                opt
                for opt in req_options
                if opt[1] <= rem_f and opt[2] <= rem_w
            ]
            if not feasible:
                continue
            best = min(
                feasible,
                key=lambda item: (abs(item[1] - f_target), item[1] + item[2], -item[5]),
            )
            selected_options.append(best[6])
            selected_ids.add(request.request_id)
            rem_f -= best[1]
            rem_w -= best[2]

        # Allocate any leftover requests only if SGP left idle capacity and pricing is favorable.
        for item in candidate_followers:
            request, req_options = item[0], item[1]
            if request.request_id in selected_ids:
                continue
            feasible = [
                opt
                for opt in req_options
                if opt[1] <= rem_f and opt[2] <= rem_w
            ]
            if not feasible:
                continue
            best = max(feasible, key=lambda opt: (opt[5], -(opt[1] + opt[2])))
            selected_options.append(best[6])
            selected_ids.add(request.request_id)
            rem_f -= best[1]
            rem_w -= best[2]

        total_profit = sum(float(opt.reward) for opt in selected_options)
        self.last_diagnostics = {
            "iterations_executed": iters_done,
            "pi_c": pi_c,
            "pi_r": pi_r,
            "active_followers": len(active_followers),
        }
        return all_candidates, selected_options, total_profit


class RAPTORSelectionAdapter:
    """Fast-timescale selector adapter wrapping RAPTOR for SimulationController."""

    def __init__(self, raptor_optimizer: RAPTOROptimizer):
        if raptor_optimizer is None:
            raise ValueError("raptor_optimizer is required.")
        self.raptor_optimizer = raptor_optimizer
        self.candidate_options = []
        self.selected_options = []
        self.lower_bound = 0.0
        self.upper_bound = None

    def optimize(self, requests):
        candidates, selected, _ = self.raptor_optimizer.optimize(requests)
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
