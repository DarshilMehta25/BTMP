class CacheReplacementCost:

    def __init__(self, download_cost,
                 installation_cost, eviction_cost,
                 interruption_cost):

        self.download_cost = download_cost
        self.installation_cost = installation_cost
        self.eviction_cost = eviction_cost
        self.interruption_cost = interruption_cost

    def calculate_total_cost(self):

        return (
            self.download_cost
            + self.installation_cost
            + self.eviction_cost
            + self.interruption_cost
        )