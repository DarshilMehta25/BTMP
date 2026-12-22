
class ServiceRequest:

    def __init__(
        self,
        request_id,
        service_class_id,
        minimum_accuracy,
        deadline,
        spectral_efficiency,
        local_inference_time,
        local_cost,
        device_costs=None,
        arrival_slot=0,
        model_id=None,
        model_name=None,

    ):
        self.is_failed = False
        self.actual_latency = None

        # Request identification
        self.request_id = request_id
        self.service_class_id = service_class_id
        self.model_id = model_id
        self.model_name = model_name

        # Quality of service requirements
        self.minimum_accuracy = float(minimum_accuracy)
        self.deadline = float(deadline)

        # Communication characteristics
        self.spectral_efficiency = float(spectral_efficiency)

        # Device-side characteristics
        self.local_inference_time = float(local_inference_time)
        self.local_cost = float(local_cost)

        # Device cost for each configuration
        self.device_costs = device_costs or {}

        # Arrival information
        self.arrival_slot = int(arrival_slot)

        # Runtime status
        self.is_accepted = False
        self.is_completed = False
        self.selected_configuration_id = None

        # Validation
        if not 0 <= self.minimum_accuracy <= 1:
            raise ValueError("Minimum accuracy must be between 0 and 1.")

        if self.deadline <= 0:
            raise ValueError("Deadline must be positive.")

        if self.spectral_efficiency <= 0:
            raise ValueError("Spectral efficiency must be positive.")

        if self.local_inference_time < 0 or self.local_cost < 0:
            raise ValueError("Local time and cost cannot be negative.")

        if self.arrival_slot < 0:
            raise ValueError("Arrival slot cannot be negative.")

        for cost in self.device_costs.values():
            if float(cost) < 0:
                raise ValueError("Device cost cannot be negative.")

    def is_configuration_eligible(self, configuration):

        if configuration.service_class_id != self.service_class_id:
            return False
        if self.model_id is not None and configuration.model_id != self.model_id:
            return False
        return configuration.satisfies_accuracy(self.minimum_accuracy)

    def get_reservation_price(self, configuration_id):
        device_cost = self.device_costs.get(configuration_id)

        if device_cost is None:
            raise ValueError(
                f"Missing device cost for configuration {configuration_id}"
            )

        return max(0.0, self.local_cost - device_cost)

    def mark_as_accepted(self, configuration_id):

        self.is_accepted = True
        self.selected_configuration_id = configuration_id

    def mark_as_completed(self, latency=None):

        if not self.is_accepted:
            raise ValueError(
                "An unaccepted request cannot be completed."
            )

        if self.is_failed:
            raise ValueError(
                "A failed request cannot be completed."
            )

        self.is_completed = True
        self.actual_latency = latency

    def mark_as_failed(self, latency=None):

        if not self.is_accepted:
            raise ValueError(
                "An unaccepted request cannot be marked as failed."
            )

        if self.is_completed:
            raise ValueError(
                "A completed request cannot be marked as failed."
            )

        self.is_failed = True
        self.actual_latency = latency

    def get_request_details(self):

        return {
            "request_id": self.request_id,
            "service_class_id": self.service_class_id,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "minimum_accuracy": self.minimum_accuracy,
            "deadline": self.deadline,
            "spectral_efficiency": self.spectral_efficiency,
            "local_inference_time": self.local_inference_time,
            "local_cost": self.local_cost,
            "device_costs": self.device_costs,
            "arrival_slot": self.arrival_slot,
            "is_accepted": self.is_accepted,
            "is_completed": self.is_completed,
            "selected_configuration_id": self.selected_configuration_id,
            "is_failed": self.is_failed,
            "actual_latency": self.actual_latency
        }
