class CacheManager:

    def __init__(self, edge_server, configuration_cache):

        self.edge_server = edge_server
        self.configuration_cache = configuration_cache

        self.cache_update_history = []

        self.total_installations = 0
        self.total_evictions = 0

    def install_configuration(self, configuration):

        result = self.configuration_cache.add_configuration(
            configuration
        )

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

        # Compare old and new cache placement.
        # Evict configurations not selected.
        # Install newly selected configurations.
        pass

    def record_cache_state(self):

        self.cache_update_history.append(
            list(self.configuration_cache.cached_configurations.keys())
        )