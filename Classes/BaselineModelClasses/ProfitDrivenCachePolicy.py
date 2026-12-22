"""Profit-driven epoch cache placement policy without fairness configuration.

Used for literature baselines (AirMUA, IMPAC, RAPTOR) whose papers assume
models are pre-deployed on edge servers and therefore do not include
fairness-aware virtual queue caching. Receives the same epoch prediction
inputs as FPTAS-FACC (minus fairness queues) and maximizes net expected
profit per unit storage within the server's cache capacity.
"""

from __future__ import annotations

from math import isfinite


class ProfitDrivenCachePolicy:
    """Epoch-level cache placement maximizing net profit without fairness queues."""

    def __init__(self, cache_capacity=None, one_per_class=True):
        if cache_capacity is not None and (not isfinite(cache_capacity) or cache_capacity <= 0):
            raise ValueError("cache_capacity must be positive and finite.")
        self.cache_capacity = None if cache_capacity is None else float(cache_capacity)
        self.one_per_class = bool(one_per_class)
        self.access_counts = {}

    def record_access(self, configuration_id, current_slot=None):
        """Record a request/access observation (no-op for profit-driven placement)."""
        self.access_counts[configuration_id] = self.access_counts.get(configuration_id, 0) + 1

    def select_placement(
        self,
        configurations,
        capacity=None,
        *,
        predicted_profit=None,
        predicted_completions=None,
        installation_costs=None,
        eviction_costs=None,
        previous_cached_configuration_ids=None,
    ):
        """Select configurations purely by net expected profit per MB without fairness."""
        limit = self.cache_capacity if capacity is None else float(capacity)
        if not isfinite(limit) or limit <= 0:
            raise ValueError("Cache capacity must be positive and finite.")

        predicted_profit = predicted_profit or {}
        installation_costs = installation_costs or {}
        eviction_costs = eviction_costs or {}
        previous_ids = set(previous_cached_configuration_ids or ())

        scored = []
        for cfg in configurations:
            storage = float(cfg.storage)
            if storage <= 0.0 or storage > limit:
                continue

            cid = cfg.configuration_id
            was_cached = cid in previous_ids
            gross_profit = float(predicted_profit.get(cid, 1.0))
            install_cost = float(installation_costs.get(cid, 0.0))
            evict_cost = float(eviction_costs.get(cid, 0.0))

            # Net transition-aware profit without any fairness queue Z_k or Lyapunov V.
            net_value = (
                gross_profit
                - (0.0 if was_cached else install_cost)
                + (evict_cost if was_cached else 0.0)
            )
            if net_value <= 0.0:
                continue

            density = net_value / storage
            scored.append((density, net_value, str(cid), cfg))

        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

        selected = []
        selected_classes = set()
        used_storage = 0.0
        for _, _, _, cfg in scored:
            class_id = getattr(cfg, "service_class_id", None)
            if self.one_per_class and class_id in selected_classes:
                continue
            size = float(cfg.storage)
            if used_storage + size <= limit:
                selected.append(cfg)
                if class_id is not None:
                    selected_classes.add(class_id)
                used_storage += size

        return selected
