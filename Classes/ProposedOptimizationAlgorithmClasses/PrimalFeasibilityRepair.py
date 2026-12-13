class PrimalFeasibilityRepair:

    def __init__(self, compute_capacity,
                 bandwidth_capacity):

        self.compute_capacity = compute_capacity
        self.bandwidth_capacity = bandwidth_capacity

        self.selected_options = []

        self.used_compute = 0
        self.used_bandwidth = 0

    def check_feasibility(self, option):

        return (
            self.used_compute + option.computation
            <= self.compute_capacity
            and
            self.used_bandwidth + option.bandwidth
            <= self.bandwidth_capacity
        )

    def add_option(self, candidate):

        option = candidate.allocation_option

        if not self.check_feasibility(option):
            return False

        self.selected_options.append(candidate)

        self.used_compute += option.computation
        self.used_bandwidth += option.bandwidth

        return True

    def repair_solution(self, candidates):

        pass

    def get_feasible_solution(self):

        return self.selected_options