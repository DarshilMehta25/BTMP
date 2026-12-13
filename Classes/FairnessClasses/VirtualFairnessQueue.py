class VirtualFairnessQueue:

    def __init__(self, class_id, minimum_completion_ratio):

        self.class_id = class_id

        self.minimum_completion_ratio = (
            minimum_completion_ratio
        )

        self.queue_value = 0

        self.queue_history = []

    def update_queue(self, total_arrivals, successful_completions):

        required_completions = (
            self.minimum_completion_ratio * total_arrivals
        )

        self.queue_value = max(
            0,
            self.queue_value
            + required_completions
            - successful_completions
        )

        self.queue_history.append(self.queue_value)

    def get_queue_value(self):

        return self.queue_value