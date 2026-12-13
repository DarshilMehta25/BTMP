class FASRA:

    def __init__(self, edge_server, configuration_cache,
                 fairness_manager, resource_allocator,
                 latency_calculator, lyapunov_parameter):

        self.edge_server = edge_server
        self.configuration_cache = configuration_cache

        self.fairness_manager = fairness_manager
        self.resource_allocator = resource_allocator

        self.latency_calculator = latency_calculator

        self.V = lyapunov_parameter

        self.lr_pdh = LRPDH(
            edge_server.computation,
            edge_server.bandwidth,
            number_of_iterations=100
        )

        self.pfr = PrimalFeasibilityRepair(
            edge_server.computation,
            edge_server.bandwidth
        )

        self.candidate_options = []
        self.selected_requests = []

    def identify_feasible_configurations(self, request):

        feasible_configurations = []

        for configuration in self.configuration_cache.get_cached_configurations():

            if configuration.class_id != request.class_id:
                continue

            if configuration.accuracy < request.minimum_accuracy:
                continue

            feasible_configurations.append(configuration)

        return feasible_configurations

    def generate_candidates(self, requests):

        pass

    def calculate_candidate_rewards(self):

        pass

    def select_requests(self, requests):

        pass

    def allocate_resources(self):

        pass

    def execute_inference(self):

        pass

    def update_fairness_queues(self):

        pass