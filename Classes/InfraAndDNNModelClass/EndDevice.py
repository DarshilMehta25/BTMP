
class EndDevice:

    def __init__(
        self,
        device_id,
        local_computation,
        local_inference_time,
        communication_power,
        service_class_id
    ):

        # Device identification
        self.device_id = device_id
        self.service_class_id = service_class_id

        # Device capabilities
        self.local_computation = float(local_computation)
        self.local_inference_time = float(local_inference_time)
        self.communication_power = float(communication_power)

        # Statistics
        self.total_requests = 0
        self.successful_requests = 0

        # Validation
        if self.local_computation < 0:
            raise ValueError("Local computation cannot be negative.")

        if self.local_inference_time < 0:
            raise ValueError("Local inference time cannot be negative.")

        if self.communication_power < 0:
            raise ValueError("Communication power cannot be negative.")

    def get_device_details(self):

        return {
            "device_id": self.device_id,
            "service_class_id": self.service_class_id,
            "local_computation": self.local_computation,
            "local_inference_time": self.local_inference_time,
            "communication_power": self.communication_power,
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests
        }

    def record_request(self):

        self.total_requests += 1

    def record_successful_request(self):

        self.successful_requests += 1

    def get_success_rate(self):

        if self.total_requests == 0:
            return 0.0

        return self.successful_requests / self.total_requests

    def display_device_details(self):

        print("\n========== END DEVICE ==========")
        print("Device ID:", self.device_id)
        print("Service Class:", self.service_class_id)
        print("Local Computation:", self.local_computation)
        print("Local Inference Time:", self.local_inference_time)
        print("Communication Power:", self.communication_power)
        print("Total Requests:", self.total_requests)
        print("Successful Requests:", self.successful_requests)
        print("Success Rate:", self.get_success_rate())
        print("================================\n")
