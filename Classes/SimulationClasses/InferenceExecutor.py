
class InferenceExecutor:

    def __init__(self, latency_calculator):

        self.latency_calculator = latency_calculator

        self.completed_requests = []
        self.failed_requests = []

    def execute_request(self, request, configuration):

        # Request must have accepted resources
        if not request.is_accepted:
            raise ValueError(
                "Cannot execute a request that has not been accepted."
            )

        if not hasattr(request, "allocated_computation"):
            raise ValueError(
                "Request has no computation allocation."
            )

        if not hasattr(request, "allocated_bandwidth"):
            raise ValueError(
                "Request has no bandwidth allocation."
            )

        # Calculate actual inference latency
        latency = self.latency_calculator.calculate_latency(
            request,
            configuration,
            request.allocated_computation,
            request.allocated_bandwidth
        )

        # Check request deadline
        if latency <= request.deadline:

            request.mark_as_completed(latency)

            self.completed_requests.append(request)

            return True

        else:

            request.mark_as_failed(latency)

            self.failed_requests.append(request)

            return False

    def get_execution_statistics(self):

        total = (
            len(self.completed_requests)
            + len(self.failed_requests)
        )

        success_rate = (
            len(self.completed_requests) / total
            if total > 0 else 0.0
        )

        return {
            "total_executed": total,
            "completed": len(self.completed_requests),
            "failed": len(self.failed_requests),
            "success_rate": success_rate
        }
