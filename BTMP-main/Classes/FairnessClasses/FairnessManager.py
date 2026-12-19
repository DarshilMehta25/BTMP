
class FairnessManager:

    def __init__(self, service_classes):

        self.service_classes = {
            service_class.service_class_id: service_class
            for service_class in service_classes
        }

        # One virtual fairness queue per service class.
        self.queues = {
            service_class_id: 0.0
            for service_class_id in self.service_classes
        }

    def update_queue(self, service_class_id, arrivals, completions):

        if service_class_id not in self.queues:
            raise ValueError("Unknown service class.")

        if arrivals < 0 or completions < 0:
            raise ValueError("Arrivals and completions cannot be negative.")

        q_k = self.service_classes[
            service_class_id
        ].minimum_completion_ratio

        current_queue = self.queues[service_class_id]

        self.queues[service_class_id] = max(
            0.0,
            current_queue + q_k * arrivals - completions
        )

        return self.queues[service_class_id]

    def update_all_queues(self, slot_arrivals, slot_completions):

        for service_class_id in self.queues:

            arrivals = slot_arrivals.get(service_class_id, 0)
            completions = slot_completions.get(service_class_id, 0)

            self.update_queue(
                service_class_id,
                arrivals,
                completions
            )

    def get_queue(self, service_class_id):

        return self.queues[service_class_id]

    def get_all_queues(self):

        return self.queues.copy()

    def reset_queues(self):
        """
        Only for initializing a fresh simulation,
        not for resetting at epoch boundaries.
        """
        for service_class_id in self.queues:
            self.queues[service_class_id] = 0.0
