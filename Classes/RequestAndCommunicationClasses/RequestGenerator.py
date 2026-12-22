
import numpy as np

from math import isfinite, pi, sin

from Classes.RequestAndCommunicationClasses.ServiceRequest import ServiceRequest


class RequestGenerator:

    def __init__(
        self,
        service_classes,
        devices,
        arrival_rates,
        accuracy_ranges,
        deadline_ranges,
        spectral_efficiency_range,
        device_costs=None,
        random_seed=None,
        local_costs=None,
        epoch_length=20,
        demand_wave_amplitude=0.0,
        demand_wave_period_epochs=15
    ):

        if not service_classes:
            raise ValueError("Service classes cannot be empty.")

        if not devices:
            raise ValueError("Devices cannot be empty.")

        self.service_classes = service_classes
        self.devices = devices

        self.arrival_rates = arrival_rates
        self.accuracy_ranges = accuracy_ranges
        self.deadline_ranges = deadline_ranges
        self.spectral_efficiency_range = spectral_efficiency_range

        # Device-side costs:
        # {device_id: {configuration_id: device_cost}}
        self.device_costs = device_costs or {}

        # Local inference costs:
        # {device_id: local_inference_cost}
        self.local_costs = local_costs or {}

        if not isinstance(epoch_length, int) or epoch_length <= 0:
            raise ValueError("Epoch length must be a positive integer.")
        if not isfinite(demand_wave_amplitude) or not 0.0 <= demand_wave_amplitude < 1.0:
            raise ValueError("demand_wave_amplitude must be in [0, 1).")
        if not isfinite(demand_wave_period_epochs) or demand_wave_period_epochs <= 0:
            raise ValueError("demand_wave_period_epochs must be positive.")

        self.epoch_length = epoch_length
        self.demand_wave_amplitude = float(demand_wave_amplitude)
        self.demand_wave_period_epochs = float(demand_wave_period_epochs)

        self.rng = np.random.default_rng(random_seed)
        self.request_counter = 0

        self.devices_by_class = {}

        # ==========================================
        # GROUP DEVICES BY SERVICE CLASS
        # ==========================================

        for device in devices:

            self.devices_by_class.setdefault(
                device.service_class_id, []
            ).append(device)

        # ==========================================
        # VALIDATE SERVICE CLASS INPUTS
        # ==========================================

        for service_class in service_classes:

            class_id = service_class.service_class_id

            if class_id not in self.devices_by_class:
                raise ValueError(
                    f"No devices found for service class {class_id}."
                )

            if class_id not in arrival_rates:
                raise ValueError(
                    f"Missing arrival rate for service class {class_id}."
                )

            arrival_rate = arrival_rates[class_id]

            if (
                not isfinite(arrival_rate)
                or arrival_rate < 0
            ):
                raise ValueError(
                    f"Invalid arrival rate for service class {class_id}."
                )

            if class_id not in accuracy_ranges:
                raise ValueError(
                    f"Missing accuracy range for service class {class_id}."
                )

            if class_id not in deadline_ranges:
                raise ValueError(
                    f"Missing deadline range for service class {class_id}."
                )

            self._validate_range(
                accuracy_ranges[class_id],
                "Accuracy",
                minimum=0.0,
                maximum=1.0
            )

            self._validate_range(
                deadline_ranges[class_id],
                "Deadline",
                minimum=0.0
            )

        # ==========================================
        # VALIDATE SPECTRAL EFFICIENCY RANGE
        # ==========================================

        self._validate_range(
            spectral_efficiency_range,
            "Spectral efficiency",
            minimum=0.0
        )

        # ==========================================
        # VALIDATE EXPLICIT LOCAL COSTS
        # ==========================================

        for device_id, cost in self.local_costs.items():

            if not isfinite(cost) or cost < 0:
                raise ValueError(
                    f"Invalid local inference cost for device {device_id}."
                )

        # ==========================================
        # VALIDATE DEVICE-SIDE COSTS
        # ==========================================

        for device_id, configuration_costs in self.device_costs.items():

            if not isinstance(configuration_costs, dict):
                raise ValueError(
                    f"Device costs for {device_id} must be a dictionary."
                )

            for configuration_id, cost in configuration_costs.items():

                if not isfinite(cost) or cost < 0:
                    raise ValueError(
                        f"Invalid device cost for device {device_id}, "
                        f"configuration {configuration_id}."
                    )

    # ==========================================
    # RANGE VALIDATION
    # ==========================================

    @staticmethod
    def _validate_range(
        value_range,
        name,
        minimum,
        maximum=None
    ):

        if len(value_range) != 2:
            raise ValueError(
                f"{name} range must contain exactly two values."
            )

        lower, upper = value_range

        if (
            not isfinite(lower)
            or not isfinite(upper)
            or lower < minimum
            or lower >= upper
        ):
            raise ValueError(
                f"Invalid {name.lower()} range: {value_range}."
            )

        if maximum is not None and upper > maximum:
            raise ValueError(
                f"{name} range cannot exceed {maximum}."
            )

    # ==========================================
    # GET LOCAL INFERENCE COST
    # ==========================================

    def get_local_cost(self, device):

        # Explicit mapping takes priority.
        if device.device_id in self.local_costs:

            return self.local_costs[device.device_id]

        # Alternatively, use an explicitly defined local_cost
        # attribute on the device object.
        if hasattr(device, "local_cost"):

            cost = device.local_cost

            if not isfinite(cost) or cost < 0:
                raise ValueError(
                    f"Invalid local cost for device {device.device_id}."
                )

            return cost

        # Never substitute local computation capacity.
        raise ValueError(
            f"Missing local inference cost for device "
            f"{device.device_id}. Supply it through local_costs."
        )

    # ==========================================
    # GENERATE REQUESTS FOR ONE TIME SLOT
    # ==========================================

    def generate_requests(self, current_slot):

        if (
            not isinstance(current_slot, int)
            or current_slot < 0
        ):
            raise ValueError(
                "Current slot must be a nonnegative integer."
            )

        requests = []

        num_classes = len(self.service_classes)
        current_epoch = current_slot // self.epoch_length

        for class_index, service_class in enumerate(self.service_classes):

            class_id = service_class.service_class_id
            effective_rate = self.arrival_rates[class_id]
            if self.demand_wave_amplitude > 0.0:
                phase = 2.0 * pi * class_index / max(1, num_classes)
                wave = sin(
                    2.0 * pi * current_epoch / self.demand_wave_period_epochs
                    + phase
                )
                effective_rate = max(
                    0.0,
                    effective_rate * (1.0 + self.demand_wave_amplitude * wave)
                )

            # Poisson arrival process.
            number_of_requests = self.rng.poisson(effective_rate)

            for _ in range(number_of_requests):

                request = self.generate_single_request(
                    service_class,
                    current_slot
                )

                requests.append(request)

        return requests

    # ==========================================
    # GENERATE ONE REQUEST
    # ==========================================

    def generate_single_request(self, service_class, current_slot):

        class_id = service_class.service_class_id

        # Select a device belonging to the request's class.
        device = self.rng.choice(
            self.devices_by_class[class_id]
        )

        # ==========================================
        # REQUEST ACCURACY REQUIREMENT
        # ==========================================

        accuracy_min, accuracy_max = (
            self.accuracy_ranges[class_id]
        )

        minimum_accuracy = self.rng.uniform(
            accuracy_min,
            accuracy_max
        )

        # ==========================================
        # REQUEST DEADLINE
        # ==========================================

        deadline_min, deadline_max = (
            self.deadline_ranges[class_id]
        )

        deadline = self.rng.uniform(
            deadline_min,
            deadline_max
        )

        # ==========================================
        # SPECTRAL EFFICIENCY
        # ==========================================

        eta_min, eta_max = self.spectral_efficiency_range

        spectral_efficiency = self.rng.uniform(
            eta_min,
            eta_max
        )

        # ==========================================
        # LOCAL INFERENCE COST
        # ==========================================

        local_cost = self.get_local_cost(device)

        # ==========================================
        # DEVICE-SIDE COSTS
        # ==========================================

        # Mapping:
        # {configuration_id: device_cost}
        costs = self.device_costs.get(
            device.device_id,
            {}
        )

        # ==========================================
        # CREATE REQUEST
        # ==========================================

        self.request_counter += 1

        request = ServiceRequest(
            request_id=self.request_counter,
            service_class_id=class_id,
            minimum_accuracy=minimum_accuracy,
            deadline=deadline,
            spectral_efficiency=spectral_efficiency,
            local_inference_time=device.local_inference_time,
            local_cost=local_cost,
            device_costs=costs,
            arrival_slot=current_slot,
            model_id=getattr(service_class, "model_id", None),
            model_name=getattr(service_class, "model_name", None),
        )

        device.record_request()

        return request
