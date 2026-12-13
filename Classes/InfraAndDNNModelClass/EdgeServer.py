class EdgeServer:

    def __init__(self, server_id, storage, computation, bandwidth,
                 compute_cost, bandwidth_cost):

        self.server_id = server_id

        # Total resources
        self.storage = storage              # S
        self.computation = computation      # F
        self.bandwidth = bandwidth          # W

        # Resource costs
        self.compute_cost = compute_cost    # cf
        self.bandwidth_cost = bandwidth_cost  # cw

        # Available resources
        self.available_storage = storage
        self.available_computation = computation
        self.available_bandwidth = bandwidth

        # Configurations currently stored
        self.cached_configurations = []

    def get_available_resources(self):
        return {
            "storage": self.available_storage,
            "computation": self.available_computation,
            "bandwidth": self.available_bandwidth
        }

    def reset_resources(self):
        self.available_computation = self.computation
        self.available_bandwidth = self.bandwidth

    def display_server_details(self):
        print("Server ID:", self.server_id)
        print("Storage:", self.storage)
        print("Computation:", self.computation)
        print("Bandwidth:", self.bandwidth)