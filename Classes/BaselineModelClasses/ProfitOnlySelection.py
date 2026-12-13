class ProfitOnlySelection:

    def __init__(self, lyapunov_parameter):

        self.V = lyapunov_parameter

        self.selected_requests = []

        self.candidate_options = []

    def calculate_reward(self, candidate):

        request = candidate.request
        option = candidate.allocation_option

        revenue = request.reservation_price

        return self.V * (
            revenue
            - option.computation
            - option.bandwidth
        )

    def select_requests(self, candidates):

        pass