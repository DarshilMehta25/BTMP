
class EdgeServer:

    def __init__(
        self,
        server_id,
        storage,
        computation,
        bandwidth,
        compute_cost,
        bandwidth_cost
    ):
        # Server identification
        self.server_id = server_id

        # Total server capacities
        self.storage = float(storage)              # S
        self.computation = float(computation)      # F
        self.bandwidth = float(bandwidth)          # W

        # Resource costs
        self.compute_cost = float(compute_cost)    # cf
        self.bandwidth_cost = float(bandwidth_cost)  # cw

        # Validate capacities
        if self.storage < 0:
            raise ValueError("Storage cannot be negative.")

        if self.computation < 0:
            raise ValueError("Computation cannot be negative.")

        if self.bandwidth < 0:
            raise ValueError("Bandwidth cannot be negative.")

        if self.compute_cost < 0 or self.bandwidth_cost < 0:
            raise ValueError("Resource costs cannot be negative.")

        # Available resources
        self.available_storage = self.storage
        self.available_computation = self.computation
        self.available_bandwidth = self.bandwidth

        # Cached configurations
        self.cached_configurations = {}

    # ----------------------------------------
    # RESOURCE INFORMATION
    # ----------------------------------------

    def get_available_resources(self):

        return {
            "storage": self.available_storage,
            "computation": self.available_computation,
            "bandwidth": self.available_bandwidth
        }

    def get_total_resources(self):

        return {
            "storage": self.storage,
            "computation": self.computation,
            "bandwidth": self.bandwidth
        }

    # ----------------------------------------
    # COMPUTATION ALLOCATION
    # ----------------------------------------

    def allocate_computation(self, amount):

        amount = float(amount)

        if amount < 0:
            raise ValueError("Computation allocation cannot be negative.")

        if amount > self.available_computation:
            return False

        self.available_computation -= amount
        return True

    def release_computation(self, amount):

        amount = float(amount)

        if amount < 0:
            raise ValueError("Released computation cannot be negative.")

        if self.available_computation + amount > self.computation:
            raise ValueError("Cannot release more computation than allocated.")

        self.available_computation += amount

    # ----------------------------------------
    # BANDWIDTH ALLOCATION
    # ----------------------------------------

    def allocate_bandwidth(self, amount):

        amount = float(amount)

        if amount < 0:
            raise ValueError("Bandwidth allocation cannot be negative.")

        if amount > self.available_bandwidth:
            return False

        self.available_bandwidth -= amount
        return True

    def release_bandwidth(self, amount):

        amount = float(amount)

        if amount < 0:
            raise ValueError("Released bandwidth cannot be negative.")

        if self.available_bandwidth + amount > self.bandwidth:
            raise ValueError("Cannot release more bandwidth than allocated.")

        self.available_bandwidth += amount

    # ----------------------------------------
    # RESOURCE RESET
    # ----------------------------------------

    def reset_resources(self):

        self.available_computation = self.computation
        self.available_bandwidth = self.bandwidth

    # ----------------------------------------
    # STORAGE MANAGEMENT
    # ----------------------------------------

    def get_used_storage(self):

        return sum(
            configuration.storage
            for configuration in self.cached_configurations.values()
        )

    def get_available_storage(self):

        return self.storage - self.get_used_storage()

    def add_cached_configuration(self, configuration):

        config_id = configuration.configuration_id

        if config_id in self.cached_configurations:
            return False

        if configuration.storage > self.get_available_storage():
            return False

        self.cached_configurations[config_id] = configuration
        configuration.is_cached = True

        return True

    def remove_cached_configuration(self, configuration_id):

        configuration = self.cached_configurations.pop(
            configuration_id, None
        )

        if configuration is None:
            return False

        configuration.is_cached = False
        return True

    def is_configuration_cached(self, configuration_id):

        return configuration_id in self.cached_configurations

    # ----------------------------------------
    # SERVER INFORMATION
    # ----------------------------------------

    def display_server_details(self):

        print("\n========== EDGE SERVER ==========")
        print("Server ID:", self.server_id)

        print("Storage:", self.storage)
        print("Used Storage:", self.get_used_storage())
        print("Available Storage:", self.get_available_storage())

        print("Total Computation:", self.computation)
        print("Available Computation:", self.available_computation)

        print("Total Bandwidth:", self.bandwidth)
        print("Available Bandwidth:", self.available_bandwidth)

        print("Compute Cost:", self.compute_cost)
        print("Bandwidth Cost:", self.bandwidth_cost)

        print("Cached Configurations:",
              len(self.cached_configurations))

        print("=================================\n")

    def get_all_cached_configurations(self):
        return list(self.cached_configurations.values())