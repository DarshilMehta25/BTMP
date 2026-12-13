class Configuration:

    def __init__(self, configuration_id, class_id,
                 storage, accuracy, computation_workload,
                 feature_map_size):

        self.configuration_id = configuration_id
        self.class_id = class_id

        # Configuration requirements
        self.storage = storage
        self.accuracy = accuracy
        self.computation_workload = computation_workload
        self.feature_map_size = feature_map_size

        # Cache status
        self.is_cached = False

        # Historical usage
        self.access_count = 0
        self.last_access_time = -1

    def update_access(self, current_time):
        self.access_count += 1
        self.last_access_time = current_time

    def display_configuration(self):
        print("Configuration:", self.configuration_id)
        print("Storage:", self.storage)
        print("Accuracy:", self.accuracy)
        print("Computation:", self.computation_workload)
        print("Feature Map Size:", self.feature_map_size)