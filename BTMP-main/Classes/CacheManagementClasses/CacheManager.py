class CacheManager:
    """Apply epoch-level cache placements and record cache changes.

    This class manages the physical cache transition only. Monetary
    installation/eviction costs belong in the FPTAS-FACC objective and are
    intentionally not inferred from storage size or installation counters.
    """

    def __init__(self, edge_server, configuration_cache, replacement_cost_model=None):
        if edge_server is None:
            raise ValueError("edge_server must be provided.")
        if configuration_cache is None:
            raise ValueError("configuration_cache must be provided.")

        self.edge_server = edge_server
        self.configuration_cache = configuration_cache
        self.replacement_cost_model = replacement_cost_model
        self.total_replacement_cost = 0.0
        self.cache_update_history = []
        self.total_installations = 0
        self.total_evictions = 0
        self.total_cache_updates = 0
        self.total_replacement_events = 0
        self.replacement_cost_breakdown = {
            "download": 0.0, "installation": 0.0,
            "eviction": 0.0, "interruption": 0.0,
        }

    def install_configuration(self, configuration):
        result = self.configuration_cache.add_configuration(configuration)
        if result:
            self.total_installations += 1
        return result

    def evict_configuration(self, configuration_id):
        result = self.configuration_cache.remove_configuration(
            configuration_id
        )
        if result:
            self.total_evictions += 1
        return result

    def update_cache(self, selected_configurations):
        """Replace the current cache with a complete selected placement.

        The target placement is validated before any mutation. The returned
        dictionary reports the actual additions and removals for this update.
        """
        selected_list = list(selected_configurations)
        selected = {}
        for configuration in selected_list:
            if configuration is None:
                raise ValueError("Selected configurations cannot contain None.")
            config_id = configuration.configuration_id
            if config_id in selected:
                raise ValueError(
                    f"Duplicate configuration ID in placement: {config_id}"
                )
            selected[config_id] = configuration

        capacity = float(self.configuration_cache.capacity)
        required_storage = sum(
            float(configuration.storage)
            for configuration in selected.values()
        )
        if required_storage > capacity:
            raise ValueError(
                "Selected configurations exceed cache capacity: "
                f"required={required_storage}, capacity={capacity}."
            )

        current_configurations = {
            configuration.configuration_id: configuration
            for configuration in self.configuration_cache.get_cached_configurations()
        }
        current_ids = set(current_configurations)
        selected_ids = set(selected)

        to_evict = sorted(current_ids - selected_ids, key=str)
        to_install = sorted(selected_ids - current_ids, key=str)

        evicted_configurations = [current_configurations[cid] for cid in to_evict]
        installed_configurations = [selected[cid] for cid in to_install]
        replacement_cost = 0.0
        if self.replacement_cost_model is not None:
            replacement_cost = self.replacement_cost_model.calculate_epoch_cost(
                installed_configurations, evicted_configurations
            )

        # Evict first so that newly selected configurations can use the freed
        # storage. All expected validation failures have already been checked.
        for config_id in to_evict:
            if not self.evict_configuration(config_id):
                raise RuntimeError(
                    f"Failed to evict configuration {config_id}."
                )

        for config_id in to_install:
            if not self.install_configuration(selected[config_id]):
                raise RuntimeError(
                    f"Failed to install configuration {config_id}."
                )

        self.record_cache_state()
        self.total_replacement_cost += replacement_cost
        self.total_cache_updates += 1
        self.total_replacement_events += len(to_install) + len(to_evict)
        if self.replacement_cost_model is not None:
            breakdown = self.replacement_cost_model.get_last_breakdown()
            for component in self.replacement_cost_breakdown:
                self.replacement_cost_breakdown[component] += float(
                    breakdown.get(component, 0.0)
                )

        return {
            "installed_configuration_ids": to_install,
            "evicted_configuration_ids": to_evict,
            "cached_configuration_ids": sorted(selected_ids, key=str),
            "used_storage": self.configuration_cache.get_used_storage(),
            "available_storage": self.configuration_cache.get_available_storage(),
            "replacement_cost": replacement_cost,
            "cumulative_replacement_cost": self.total_replacement_cost,
            "cache_updates": self.total_cache_updates,
            "replacement_events": self.total_replacement_events,
            "cost_breakdown": self.replacement_cost_model.get_last_breakdown()
                if self.replacement_cost_model is not None else {},
        }

    # Read-through interface used by SimulationController and MetricsCollector.
    # Keeping these methods here lets the simulation use one shared CacheManager
    # for placement updates and cache-utilization measurements.
    @property
    def capacity(self):
        return self.configuration_cache.capacity

    def get_used_storage(self):
        return self.configuration_cache.get_used_storage()

    def get_available_storage(self):
        return self.configuration_cache.get_available_storage()

    def get_cached_configurations(self):
        return self.configuration_cache.get_cached_configurations()

    def contains(self, configuration_id):
        return self.configuration_cache.contains(configuration_id)

    def get_cache_status(self):
        return self.configuration_cache.get_cache_status()

    def record_cache_state(self):
        self.cache_update_history.append(
            list(self.configuration_cache.edge_server.cached_configurations.keys())
        )
