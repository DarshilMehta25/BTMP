class LRPDH:

    def __init__(self, compute_capacity,
                 bandwidth_capacity,
                 number_of_iterations):

        self.compute_capacity = compute_capacity
        self.bandwidth_capacity = bandwidth_capacity

        self.number_of_iterations = number_of_iterations

        # Lagrangian multipliers
        self.lambda_compute = 0
        self.lambda_bandwidth = 0

        # Optimization results
        self.selected_options = []

        self.upper_bound = 0
        self.lower_bound = 0

    def initialize_multipliers(self):

        self.lambda_compute = 0
        self.lambda_bandwidth = 0

    def calculate_adjusted_reward(self, candidate):

        option = candidate.allocation_option

        return (
            candidate.net_lyapunov_reward
            - self.lambda_compute * option.computation
            - self.lambda_bandwidth * option.bandwidth
        )

    def solve_relaxed_problem(self, candidates):

        pass

    def update_multipliers(self, used_compute, used_bandwidth,
                           step_size):

        compute_violation = (
            used_compute - self.compute_capacity
        )

        bandwidth_violation = (
            used_bandwidth - self.bandwidth_capacity
        )

        self.lambda_compute = max(
            0,
            self.lambda_compute
            + step_size * compute_violation
        )

        self.lambda_bandwidth = max(
            0,
            self.lambda_bandwidth
            + step_size * bandwidth_violation
        )

    def calculate_upper_bound(self):

        pass

    def generate_primal_solution(self, candidates):

        pass