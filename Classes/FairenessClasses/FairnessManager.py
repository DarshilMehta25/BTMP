class FairnessManager:

    def __init__(self, service_classes):

        self.queues = {}

        for service_class in service_classes:

            self.queues[service_class.class_id] = (
                VirtualFairnessQueue(
                    service_class.class_id,
                    service_class.minimum_completion_ratio
                )
            )

    def update_fairness(self, class_id, arrivals, completions):

        self.queues[class_id].update_queue(
            arrivals,
            completions
        )

    def get_fairness_queue(self, class_id):

        return self.queues[class_id].get_queue_value()

    def get_all_queue_values(self):

        return {
            class_id: queue.queue_value
            for class_id, queue in self.queues.items()
        }

    def calculate_completion_ratio(self, arrivals, completions):

        if arrivals == 0:
            return 0

        return completions / arrivals