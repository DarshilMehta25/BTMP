
class ConfigurationCache:

    def __init__(self, edge_server):
        self.edge_server = edge_server
        self.capacity = edge_server.storage

    def get_used_storage(self):
        return self.edge_server.get_used_storage()

    def get_available_storage(self):
        return self.capacity - self.get_used_storage()

    def get_cached_configurations(self):
        return self.edge_server.get_all_cached_configurations()

    def contains(self, configuration_id):
        return self.edge_server.is_configuration_cached(configuration_id)

    def add_configuration(self, configuration):
        return self.edge_server.add_cached_configuration(configuration)

    def remove_configuration(self, configuration_id):
        return self.edge_server.remove_cached_configuration(configuration_id)

    def apply_placement(self, selected_configurations):
        """
        Apply a complete cache placement at an epoch boundary.
        selected_configurations: iterable of Configuration objects.
        """

        selected = {
            config.configuration_id: config
            for config in selected_configurations
        }

        required_storage = sum(
            config.storage for config in selected.values()
        )

        if required_storage > self.capacity:
            raise ValueError("Selected configurations exceed cache capacity.")

        # Remove configurations not selected for the new epoch.
        current_ids = set(self.edge_server.cached_configurations.keys())
        selected_ids = set(selected.keys())

        for config_id in current_ids - selected_ids:
            self.remove_configuration(config_id)

        # Add newly selected configurations.
        for config_id, configuration in selected.items():
            if not self.contains(config_id):
                if not self.add_configuration(configuration):
                    raise RuntimeError(
                        f"Could not cache configuration {config_id}"
                    )

        return True

    def get_cache_status(self):
        return {
            "capacity": self.capacity,
            "used_storage": self.get_used_storage(),
            "available_storage": self.get_available_storage(),
            "number_of_configurations": len(
                self.edge_server.cached_configurations
            ),
            "configuration_ids": list(
                self.edge_server.cached_configurations.keys()
            )
        }
