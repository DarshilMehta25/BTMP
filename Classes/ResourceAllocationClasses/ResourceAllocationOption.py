class ResourceAllocationOption:

    def __init__(self, option_id, request_id,
                 configuration_id, computation,
                 bandwidth):

        self.option_id = option_id

        self.request_id = request_id
        self.configuration_id = configuration_id

        self.computation = computation
        self.bandwidth = bandwidth

        self.latency = 0

        self.is_feasible = False

        self.net_reward = 0

    def set_latency(self, latency):

        self.latency = latency

    def check_deadline(self, deadline):

        self.is_feasible = self.latency <= deadline

        return self.is_feasible