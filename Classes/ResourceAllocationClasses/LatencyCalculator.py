class LatencyCalculator:

    def __init__(self, network, inference_overhead):

        self.network = network
        self.inference_overhead = inference_overhead

    def calculate_latency(self, request, configuration,
                          computation, bandwidth):

        if computation <= 0 or bandwidth <= 0:
            return float('inf')

        edge_computation_time = (
            configuration.computation_workload / computation
        )

        transmission_time = self.network.calculate_transmission_time(
            configuration.feature_map_size,
            request.spectral_efficiency,
            bandwidth
        )

        total_latency = (
            edge_computation_time
            + transmission_time
            + self.inference_overhead
        )

        return total_latency