class FPTASFACC:
    """FPTAS for fairness-aware configuration caching.

    Installation and eviction costs are per-configuration monetary estimates.
    No estimates are invented when callers omit them.
    """

    def __init__(self, cache_capacity, epsilon, V, one_per_class=False):
        if cache_capacity <= 0:
            raise ValueError("Cache capacity must be positive.")
        if not 0 < epsilon < 1:
            raise ValueError("Epsilon must be between 0 and 1.")
        if V <= 0:
            raise ValueError("V must be positive.")
        self.cache_capacity = cache_capacity
        self.epsilon = epsilon
        self.V = V
        self.one_per_class = bool(one_per_class)
        self.last_value_breakdown = {}
        self.last_eviction_cost_constant = 0.0

    @staticmethod
    def _cost(costs, config_id):
        value = float(costs.get(config_id, 0.0))
        if value < 0:
            raise ValueError("Cache replacement costs cannot be negative.")
        return value

    def calculate_configuration_values(
        self, configurations, predicted_profit, predicted_completions,
        fairness_queues, previous_cached_configuration_ids=None,
        installation_costs=None, eviction_costs=None
    ):
        """Calculate additive item values including replacement effects.

        Item coefficient: V*G + Z*H - V*c_install*(1-x_prev)
                         + V*c_evict*x_prev.
        Full-objective constant: -V*sum(c_evict*x_prev).
        """
        previous_ids = set(previous_cached_configuration_ids or ())
        installation_costs = installation_costs or {}
        eviction_costs = eviction_costs or {}
        values, breakdown = {}, {}
        eviction_constant = 0.0

        for config in configurations:
            config_id = config.configuration_id
            class_id = config.service_class_id
            was_cached = config_id in previous_ids
            profit = float(predicted_profit.get(config_id, 0.0))
            completions = float(predicted_completions.get(config_id, 0.0))
            queue = float(fairness_queues.get(class_id, 0.0))
            install_cost = self._cost(installation_costs, config_id)
            evict_cost = self._cost(eviction_costs, config_id)

            operational = self.V * profit + queue * completions
            install_adjustment = 0.0 if was_cached else -self.V * install_cost
            retain_adjustment = self.V * evict_cost if was_cached else 0.0
            net_value = operational + install_adjustment + retain_adjustment
            values[config_id] = net_value
            breakdown[config_id] = {
                "operational_value": operational,
                "installation_cost": install_cost,
                "eviction_cost": evict_cost,
                "was_cached": was_cached,
                "net_item_value": net_value,
            }
            if was_cached:
                eviction_constant += self.V * evict_cost

        self.last_value_breakdown = breakdown
        self.last_eviction_cost_constant = eviction_constant
        return values

    def optimize(
        self, configurations, predicted_profit, predicted_completions,
        fairness_queues, previous_cached_configuration_ids=None,
        installation_costs=None, eviction_costs=None
    ):
        """Return selected configurations, full net value, and scaled value."""
        values = self.calculate_configuration_values(
            configurations, predicted_profit, predicted_completions,
            fairness_queues,
            previous_cached_configuration_ids=previous_cached_configuration_ids,
            installation_costs=installation_costs,
            eviction_costs=eviction_costs,
        )
        candidates = [
            c for c in configurations
            if c.storage <= self.cache_capacity and values[c.configuration_id] > 0
        ]
        if not candidates:
            return [], -self.last_eviction_cost_constant, 0

        n = len(candidates)
        max_value = max(values[c.configuration_id] for c in candidates)
        scale = self.epsilon * max_value / n
        scaled_by_id = {
            c.configuration_id: int(values[c.configuration_id] / scale)
            for c in candidates
        }

        if not self.one_per_class:
            scaled = [scaled_by_id[c.configuration_id] for c in candidates]
            total_scaled = sum(scaled)

            inf = float("inf")
            dp = [[inf] * (total_scaled + 1) for _ in range(n + 1)]
            dp[0][0] = 0
            for j, config in enumerate(candidates, start=1):
                item_value = scaled[j - 1]
                for p in range(total_scaled + 1):
                    exclude = dp[j - 1][p]
                    include = inf
                    if p >= item_value:
                        include = config.storage + dp[j - 1][p - item_value]
                    dp[j][p] = min(exclude, include)

            best_scaled = next(
                p for p in range(total_scaled, -1, -1)
                if dp[n][p] <= self.cache_capacity
            )
            selected, remaining = [], best_scaled
            for j in range(n, 0, -1):
                if dp[j][remaining] != dp[j - 1][remaining]:
                    selected.append(candidates[j - 1])
                    remaining -= scaled[j - 1]
            selected.reverse()
        else:
            groups_dict = {}
            for config in candidates:
                groups_dict.setdefault(config.service_class_id, []).append(config)
            groups = [groups_dict[cid] for cid in sorted(groups_dict, key=str)]
            g_count = len(groups)
            total_scaled = sum(
                max(scaled_by_id[c.configuration_id] for c in group)
                for group in groups
            )
            inf = float("inf")
            dp = [[inf] * (total_scaled + 1) for _ in range(g_count + 1)]
            choice = [[None] * (total_scaled + 1) for _ in range(g_count + 1)]
            dp[0][0] = 0

            for g_idx, group in enumerate(groups, start=1):
                for p in range(total_scaled + 1):
                    best_weight = dp[g_idx - 1][p]
                    best_cfg = None
                    for config in group:
                        item_val = scaled_by_id[config.configuration_id]
                        if p >= item_val:
                            cand_weight = config.storage + dp[g_idx - 1][p - item_val]
                            if cand_weight < best_weight:
                                best_weight = cand_weight
                                best_cfg = config
                    dp[g_idx][p] = best_weight
                    choice[g_idx][p] = best_cfg

            best_scaled = next(
                p for p in range(total_scaled, -1, -1)
                if dp[g_count][p] <= self.cache_capacity
            )
            selected, remaining = [], best_scaled
            for g_idx in range(g_count, 0, -1):
                chosen = choice[g_idx][remaining]
                if chosen is not None:
                    selected.append(chosen)
                    remaining -= scaled_by_id[chosen.configuration_id]
            selected.reverse()

        selected_item_value = sum(values[c.configuration_id] for c in selected)
        full_net_value = selected_item_value - self.last_eviction_cost_constant
        return selected, full_net_value, best_scaled
