class DNNModel:

    def __init__(self, model_id, model_name,
                 architecture, model_size,
                 original_accuracy):

        self.model_id = model_id
        self.model_name = model_name
        self.architecture = architecture

        self.model_size = model_size
        self.original_accuracy = original_accuracy

        # All feasible configurations
        self.configurations = []

    def add_configuration(self, configuration):
        self.configurations.append(configuration)

    def get_configurations(self):
        return self.configurations