class Network:

    def __init__(self, total_bandwidth, propagation_delay):

        self.total_bandwidth = total_bandwidth
        self.propagation_delay = propagation_delay

    def calculate_transmission_time(self, feature_map_size,
                                    spectral_efficiency,
                                    allocated_bandwidth):

        if allocated_bandwidth <= 0:
            return float('inf')

        return feature_map_size / (
            spectral_efficiency * allocated_bandwidth
        ) + self.propagation_delay