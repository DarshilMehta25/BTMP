
class CandidateOption:

    def __init__(
        self,
        request,
        configuration,
        compute_allocation,
        bandwidth_allocation,
        reward
    ):
        if compute_allocation <= 0:
            raise ValueError("Compute allocation must be positive.")

        if bandwidth_allocation <= 0:
            raise ValueError("Bandwidth allocation must be positive.")

        self.request = request
        self.configuration = configuration

        self.request_id = request.request_id
        self.configuration_id = configuration.configuration_id
        self.service_class_id = request.service_class_id

        self.compute_allocation = compute_allocation
        self.bandwidth_allocation = bandwidth_allocation

        self.reward = reward

        # Selection variable z_ivm
        self.is_selected = False

    def select(self):
        self.is_selected = True

    def deselect(self):
        self.is_selected = False

    def get_resource_usage(self):
        return {
            "computation": self.compute_allocation,
            "bandwidth": self.bandwidth_allocation
        }

    def get_details(self):
        return {
            "request_id": self.request_id,
            "configuration_id": self.configuration_id,
            "service_class_id": self.service_class_id,
            "compute_allocation": self.compute_allocation,
            "bandwidth_allocation": self.bandwidth_allocation,
            "reward": self.reward,
            "is_selected": self.is_selected
        }
