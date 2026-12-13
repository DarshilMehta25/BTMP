class ServiceClass:

    def __init__(self, class_id, class_name,
                 minimum_completion_ratio):

        self.class_id = class_id
        self.class_name = class_name

        # Minimum required successful completion ratio
        self.minimum_completion_ratio = minimum_completion_ratio  # qk

        # Base DNN model
        self.dnn_model = None

        # Available configurations of this service
        self.configurations = []

        # Historical statistics
        self.total_requests = 0
        self.successful_requests = 0
        self.failed_requests = 0

    def set_dnn_model(self, model):
        self.dnn_model = model

    def add_configuration(self, configuration):
        self.configurations.append(configuration)

    def get_completion_ratio(self):
        if self.total_requests == 0:
            return 0

        return self.successful_requests / self.total_requests