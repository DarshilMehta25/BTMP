
class ServiceClass:

    def __init__(
        self,
        service_class_id,
        service_name,
        minimum_accuracy,
        minimum_completion_ratio,
        priority,
        model_id=None,
        model_name=None,
    ):

        self.service_class_id = service_class_id
        self.service_name = service_name
        self.model_id = model_id
        self.model_name = model_name

        self.minimum_accuracy = float(minimum_accuracy)
        self.minimum_completion_ratio = float(minimum_completion_ratio)
        self.priority = float(priority)

        # Runtime statistics
        self.total_requests = 0
        self.completed_requests = 0

        # Validation
        if not 0 <= self.minimum_accuracy <= 1:
            raise ValueError("Minimum accuracy must be between 0 and 1.")

        if not 0 <= self.minimum_completion_ratio <= 1:
            raise ValueError("Minimum completion ratio must be between 0 and 1.")

        if self.priority < 0:
            raise ValueError("Priority cannot be negative.")

    def record_request(self):
        self.total_requests += 1

    def record_completion(self):
        self.completed_requests += 1

    def get_completion_ratio(self):

        if self.total_requests == 0:
            return 0.0

        return self.completed_requests / self.total_requests

    def get_remaining_requests(self):

        return max(
            0,
            self.total_requests - self.completed_requests
        )

    def get_service_class_details(self):

        return {
            "service_class_id": self.service_class_id,
            "service_name": self.service_name,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "minimum_accuracy": self.minimum_accuracy,
            "minimum_completion_ratio": self.minimum_completion_ratio,
            "priority": self.priority,
            "total_requests": self.total_requests,
            "completed_requests": self.completed_requests,
            "actual_completion_ratio": self.get_completion_ratio()
        }

    def display_service_class(self):

        print("\n========== SERVICE CLASS ==========")
        print("ID:", self.service_class_id)
        print("Name:", self.service_name)
        print("Minimum Accuracy:", self.minimum_accuracy)
        print("Minimum Completion Ratio:", self.minimum_completion_ratio)
        print("Priority:", self.priority)
        print("Total Requests:", self.total_requests)
        print("Completed Requests:", self.completed_requests)
        print("Actual Completion Ratio:", self.get_completion_ratio())
        print("===================================\n")
