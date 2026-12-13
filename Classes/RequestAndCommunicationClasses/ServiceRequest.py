class ServiceRequest:

    def __init__(self, request_id, device_id, class_id,
                 minimum_accuracy, deadline,
                 reservation_price, arrival_time,
                 spectral_efficiency):

        self.request_id = request_id
        self.device_id = device_id
        self.class_id = class_id

        # Request requirements
        self.minimum_accuracy = minimum_accuracy
        self.deadline = deadline

        # Economic parameter
        self.reservation_price = reservation_price

        # Arrival information
        self.arrival_time = arrival_time

        # Communication parameter
        self.spectral_efficiency = spectral_efficiency

        # Request execution status
        self.status = "PENDING"

        # Selected configuration
        self.selected_configuration = None

        # Allocated resources
        self.allocated_computation = 0
        self.allocated_bandwidth = 0

        # Execution result
        self.actual_latency = 0
        self.is_successful = False

    def assign_configuration(self, configuration):
        self.selected_configuration = configuration

    def mark_completed(self, latency):
        self.actual_latency = latency
        self.is_successful = True
        self.status = "COMPLETED"

    def mark_failed(self):
        self.is_successful = False
        self.status = "FAILED"