
class DNNModel:

    def __init__(self, model_id, model_name, service_class_id):

        self.model_id = model_id
        self.model_name = model_name
        self.service_class_id = service_class_id

        # Available configurations belonging to this model
        self.configurations = {}

    def add_configuration(self, configuration):

        if configuration.model_id != self.model_id:
            raise ValueError(
                "Configuration belongs to a different DNN model."
            )

        if configuration.service_class_id != self.service_class_id:
            raise ValueError(
                "Configuration belongs to a different service class."
            )

        config_id = configuration.configuration_id

        if config_id in self.configurations:
            return False

        self.configurations[config_id] = configuration
        return True

    def remove_configuration(self, configuration_id):

        if configuration_id not in self.configurations:
            return False

        del self.configurations[configuration_id]
        return True

    def get_configuration(self, configuration_id):

        return self.configurations.get(configuration_id)

    def get_all_configurations(self):

        return list(self.configurations.values())

    def get_accuracy_feasible_configurations(self, minimum_accuracy):

        return [
            config
            for config in self.configurations.values()
            if config.accuracy >= minimum_accuracy
        ]

    def get_configurations_by_quantization(self, quantization):

        target = float(quantization)
        return [
            config
            for config in self.configurations.values()
            if abs(float(getattr(config, "quantization", 1.0)) - target) < 1e-9
        ]

    def get_model_details(self):

        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "service_class_id": self.service_class_id,
            "number_of_configurations": len(self.configurations),
            "configuration_ids": list(self.configurations.keys()),
            "quantization_levels": sorted(
                {float(getattr(c, "quantization", 1.0)) for c in self.configurations.values()},
                reverse=True,
            ),
        }
