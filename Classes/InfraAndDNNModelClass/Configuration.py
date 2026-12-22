class Configuration:
    """A deployable DNN configuration and its cache-transition metadata.

    The original seven positional arguments are preserved. Optional cost
    metadata is experimental input; the paper does not prescribe universal
    numeric values for these measurements.
    """

    def __init__(
        self,
        configuration_id,
        model_id,
        service_class_id,
        storage,
        accuracy,
        computation,
        feature_map_size,
        download_size=None,
        installation_time=0.0,
        installation_energy=0.0,
        eviction_cost=0.0,
        interruption_loss=0.0,
        quantization=1.0,
    ):
        self.configuration_id = configuration_id
        self.model_id = model_id
        self.service_class_id = service_class_id

        self.storage = self._nonnegative(storage, "Storage")
        self.accuracy = float(accuracy)
        self.quantization = float(quantization)
        self.computation = self._nonnegative(computation, "Computation")
        self.feature_map_size = self._nonnegative(
            feature_map_size, "Feature map size"
        )

        # Cache replacement metadata. download_size defaults to storage size,
        # which is a documented modelling assumption, not a paper constant.
        self.download_size = self._nonnegative(
            self.storage if download_size is None else download_size,
            "Download size",
        )
        self.installation_time = self._nonnegative(
            installation_time, "Installation time"
        )
        self.installation_energy = self._nonnegative(
            installation_energy, "Installation energy"
        )
        self.eviction_cost = self._nonnegative(eviction_cost, "Eviction cost")
        self.interruption_loss = self._nonnegative(
            interruption_loss, "Interruption loss"
        )

        self.is_cached = False

        if not 0 <= self.accuracy <= 1:
            raise ValueError("Accuracy must be between 0 and 1.")

        if not 0 < self.quantization <= 1:
            raise ValueError("Quantization must be in (0, 1].")

    @staticmethod
    def _nonnegative(value, name):
        value = float(value)
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")
        return value

    def get_configuration_details(self):
        return {
            "configuration_id": self.configuration_id,
            "model_id": self.model_id,
            "service_class_id": self.service_class_id,
            "storage": self.storage,
            "accuracy": self.accuracy,
            "quantization": self.quantization,
            "computation": self.computation,
            "feature_map_size": self.feature_map_size,
            "download_size": self.download_size,
            "installation_time": self.installation_time,
            "installation_energy": self.installation_energy,
            "eviction_cost": self.eviction_cost,
            "interruption_loss": self.interruption_loss,
            "is_cached": self.is_cached,
        }

    def satisfies_accuracy(self, minimum_accuracy):
        return self.accuracy >= minimum_accuracy

    def get_storage_requirement(self):
        return self.storage

    def mark_as_cached(self):
        self.is_cached = True

    def mark_as_not_cached(self):
        self.is_cached = False

    def display_configuration(self):
        print("\n========== CONFIGURATION ==========")
        for key, value in self.get_configuration_details().items():
            print(f"{key.replace('_', ' ').title()}: {value}")
        print("===================================\n")
