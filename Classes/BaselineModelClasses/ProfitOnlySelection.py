class ProfitOnlySelection:
    """Greedy positive-profit request selection without fairness queues."""

    def __init__(self, lyapunov_parameter):
        if lyapunov_parameter < 0:
            raise ValueError("lyapunov_parameter must be nonnegative")
        self.V = lyapunov_parameter
        self.selected_requests = []
        self.candidate_options = []

    def calculate_reward(self, candidate):
        request = candidate.request
        option = candidate.allocation_option
        revenue = float(request.reservation_price)
        return self.V * (revenue - float(option.computation) - float(option.bandwidth))

    def select_requests(self, candidates):
        """Choose at most one positive-reward option per request.

        This is a selection-only baseline. Shared compute/bandwidth feasibility
        must be enforced by the caller's resource allocator; it is not silently
        represented as part of this baseline.
        """
        best_by_request = {}
        for candidate in candidates:
            reward = self.calculate_reward(candidate)
            request_id = candidate.request.request_id
            current = best_by_request.get(request_id)
            if reward > 0 and (current is None or reward > current[0]):
                best_by_request[request_id] = (reward, candidate)
        self.candidate_options = [item[1] for item in best_by_request.values()]
        self.selected_requests = [candidate.request for candidate in self.candidate_options]
        return list(self.candidate_options)
