class GreedyResourceAllocation:

    def __init__(self, compute_capacity,
                 bandwidth_capacity):

        self.compute_capacity = compute_capacity
        self.bandwidth_capacity = bandwidth_capacity

        self.selected_options = []

        self.used_compute = 0
        self.used_bandwidth = 0

        self.selected_request_ids = set()

    def sort_candidates(self, candidates):

        return sorted(
            candidates,
            key=lambda candidate:
                candidate.net_lyapunov_reward,
            reverse=True
        )

    def allocate(self, candidates):

        pass

    def get_selected_options(self):

        return self.selected_options