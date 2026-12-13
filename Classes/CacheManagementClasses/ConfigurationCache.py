class ConfigurationCache:

    def __init__(self, storage_capacity):

        self.storage_capacity = storage_capacity
        self.used_storage = 0
        self.available_storage = storage_capacity

        self.cached_configurations = {}

    def add_configuration(self, configuration):

        if configuration.storage > self.available_storage:
            return False

        self.cached_configurations[
            configuration.configuration_id
        ] = configuration

        configuration.is_cached = True

        self.used_storage += configuration.storage
        self.available_storage -= configuration.storage

        return True

    def remove_configuration(self, configuration_id):

        if configuration_id not in self.cached_configurations:
            return False

        configuration = self.cached_configurations.pop(
            configuration_id
        )

        configuration.is_cached = False

        self.used_storage -= configuration.storage
        self.available_storage += configuration.storage

        return True

    def contains_configuration(self, configuration_id):

        return configuration_id in self.cached_configurations

    def get_cached_configurations(self):

        return list(self.cached_configurations.values())

    def get_cache_utilization(self):

        if self.storage_capacity == 0:
            return 0

        return self.used_storage / self.storage_capacity