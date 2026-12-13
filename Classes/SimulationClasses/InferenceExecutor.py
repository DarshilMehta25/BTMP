class InferenceExecutor:

    def __init__(self, latency_calculator):

        self.latency_calculator = latency_calculator

        self.completed_requests = []
        self.failed_requests = []

    def execute_request(self, request, configuration):

        latency = self.latency_calculator.calculate_latency(
            request,
            configuration,
            request.allocated_computation,
            request.allocated_bandwidth
        )

        if latency <= request.deadline:

            request.mark_completed(latency)

            self.completed_requests.append(request)

            return True

        request.mark_failed()

        self.failed_requests.append(request)

        return False