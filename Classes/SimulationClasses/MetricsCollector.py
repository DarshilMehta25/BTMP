class MetricsCollector:

    def __init__(self):

        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0

        self.total_profit = 0

        self.compute_utilization = []
        self.bandwidth_utilization = []
        self.cache_utilization = []

        self.class_completion_ratios = {}

        self.average_latency = []

    def record_request(self, successful):

        self.total_requests += 1

        if successful:
            self.successful_requests += 1
        else:
            self.failed_requests += 1

    def calculate_success_ratio(self):

        if self.total_requests == 0:
            return 0

        return self.successful_requests / self.total_requests

    def calculate_average_profit(self):

        if len(self.simulation_profit_history) == 0:
            return 0

        return sum(self.simulation_profit_history) / len(
            self.simulation_profit_history
        )