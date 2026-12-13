class ProfitEstimator:

    def __init__(self, edge_server):

        self.edge_server = edge_server

        self.predicted_revenue = {}
        self.predicted_operating_cost = {}
        self.predicted_profit = {}

    def calculate_operating_cost(self, computation, bandwidth):

        return (
            self.edge_server.compute_cost * computation
            + self.edge_server.bandwidth_cost * bandwidth
        )

    def estimate_profit(self, configuration_id,
                        predicted_revenue, predicted_cost):

        profit = predicted_revenue - predicted_cost

        self.predicted_revenue[configuration_id] = predicted_revenue
        self.predicted_operating_cost[configuration_id] = predicted_cost
        self.predicted_profit[configuration_id] = profit

        return profit