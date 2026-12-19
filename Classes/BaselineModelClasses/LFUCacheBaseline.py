class LFUCacheBaseline:
    """Least-frequently-used cache replacement baseline (LRU tie-break)."""

    def __init__(self, configuration_cache, decay_factor=1.0):
        if not 0.0 < decay_factor <= 1.0:
            raise ValueError("decay_factor must be in (0, 1].")
        self.configuration_cache = configuration_cache
        self.decay_factor = float(decay_factor)
        self.access_frequency = {}
        self.last_access = {}
        self._clock = 0

    def record_access(self, configuration_id):
        self._clock += 1
        self.access_frequency[configuration_id] = self.access_frequency.get(configuration_id, 0) + 1
        self.last_access[configuration_id] = self._clock

    def select_victim(self):
        cached_ids = {c.configuration_id for c in self.configuration_cache.get_cached_configurations()}
        candidates = [k for k in self.access_frequency if k in cached_ids]
        if not candidates:
            return None
        return min(candidates, key=lambda key: (self.access_frequency[key], self.last_access.get(key, 0)))

    def update_cache(self, new_configurations):
        for config in new_configurations:
            if config.storage > self.configuration_cache.capacity:
                continue
            while (not self.configuration_cache.contains(config.configuration_id)
                   and self.configuration_cache.get_available_storage() < config.storage):
                victim = self.select_victim()
                if victim is None:
                    cached = self.configuration_cache.get_cached_configurations()
                    if not cached:
                        break
                    victim = cached[0].configuration_id
                self.configuration_cache.remove_configuration(victim)
                self.access_frequency.pop(victim, None)
                self.last_access.pop(victim, None)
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
        """Choose an epoch placement by historical frequency (LRU tie-break)."""
        capacity = self.configuration_cache.capacity if capacity is None else float(capacity)
        if not self.access_frequency:
            ranked = self._cold_start_order(configurations)
        else:
            ranked = sorted(
                configurations,
                key=lambda c: (-self.access_frequency.get(c.configuration_id, 0),
                               -self.last_access.get(c.configuration_id, -1),
                               str(c.configuration_id)),
            )
        selected, used = [], 0.0
        for config in ranked:
            size = float(config.storage)
            if size <= capacity and used + size <= capacity:
                selected.append(config)
                used += size
        if self.decay_factor < 1.0 and self.access_frequency:
            for key in list(self.access_frequency):
                self.access_frequency[key] *= self.decay_factor
        return selected

