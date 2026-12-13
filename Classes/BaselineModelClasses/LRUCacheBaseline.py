class LRUCacheBaseline:
    """Least-recently-used cache replacement baseline."""

    def __init__(self, configuration_cache):
        self.configuration_cache = configuration_cache
        self.access_history = {}
        self._clock = 0

    def record_access(self, configuration_id, current_slot=None):
        self._clock = max(self._clock + 1, int(current_slot or 0))
        self.access_history[configuration_id] = self._clock

    def select_victim(self):
        cached_ids = {c.configuration_id for c in self.configuration_cache.get_cached_configurations()}
        candidates = {k: v for k, v in self.access_history.items() if k in cached_ids}
        if not candidates:
            return None
        return min(candidates, key=candidates.get)

    def update_cache(self, new_configurations):
        """Install requested configurations, evicting least-recently-used items.

        Existing entries are retained unless space is required. Newly installed
        entries are marked as recently used. Returns the final cache status.
        """
        for config in new_configurations:
            if config.storage > self.configuration_cache.capacity:
                continue
            while (not self.configuration_cache.contains(config.configuration_id)
                   and self.configuration_cache.get_available_storage() < config.storage):
                victim = self.select_victim()
                if victim is None:
                    # Deterministic fallback for entries never accessed.
                    cached = self.configuration_cache.get_cached_configurations()
                    if not cached:
                        break
                    victim = cached[0].configuration_id
                self.configuration_cache.remove_configuration(victim)
                self.access_history.pop(victim, None)
            if not self.configuration_cache.contains(config.configuration_id):
                self.configuration_cache.add_configuration(config)
            self.record_access(config.configuration_id)
        return self.configuration_cache.get_cache_status()
    @staticmethod
    def _cold_start_order(configurations):
        """Seed one smallest configuration per class before filling leftovers."""
        groups = {}
        for config in configurations:
            groups.setdefault(getattr(config, "service_class_id", 0), []).append(config)
        first = []
        chosen_ids = set()
        for class_id in sorted(groups, key=str):
            candidate = min(groups[class_id], key=lambda c: (float(c.storage), str(c.configuration_id)))
            first.append(candidate)
            chosen_ids.add(candidate.configuration_id)
        remaining = sorted(
            (c for c in configurations if c.configuration_id not in chosen_ids),
            key=lambda c: str(c.configuration_id),
        )
        return first + remaining

    def select_placement(self, configurations, capacity=None):
        """Choose an epoch placement by most-recent use, respecting storage."""
        capacity = self.configuration_cache.capacity if capacity is None else float(capacity)
        if not self.access_history:
            ranked = self._cold_start_order(configurations)
        else:
            ranked = sorted(
                configurations,
                key=lambda c: (-self.access_history.get(c.configuration_id, -1),
                               str(c.configuration_id)),
            )
        selected, used = [], 0.0
        for config in ranked:
            size = float(config.storage)
            if size <= capacity and used + size <= capacity:
                selected.append(config)
                used += size
        return selected

