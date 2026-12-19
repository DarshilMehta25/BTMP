class CandidateOption:

    def __init__(self, request, configuration,
                 allocation_option):

        self.request = request
        self.configuration = configuration
        self.allocation_option = allocation_option

        self.request_id = request.request_id
        self.class_id = request.class_id

        self.net_lyapunov_reward = 0

        self.is_selected = False

    def calculate_reward(self, fairness_queue,
                         V, compute_cost, bandwidth_cost):

        revenue = self.request.reservation_price

        operating_cost = (
            compute_cost * self.allocation_option.computation
            + bandwidth_cost * self.allocation_option.bandwidth
        )

        self.net_lyapunov_reward = (
            V * (revenue - operating_cost)
            + fairness_queue
        )

        return self.net_lyapunov_reward