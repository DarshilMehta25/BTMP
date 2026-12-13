class FPTASFACC:

    def __init__(self, cache_capacity, epsilon):

        self.cache_capacity = cache_capacity
        self.epsilon = epsilon

        self.configuration_values = {}
        self.selected_configurations = []

        self.dp_table = []

    def calculate_configuration_values(self, configurations,
                                       value_estimator):

        for configuration in configurations:

            value = value_estimator.configuration_values.get(
                configuration.configuration_id, 0
            )

            self.configuration_values[
                configuration.configuration_id
            ] = value

    def select_configurations(self, configurations):

        # Implement FPTAS:
        # 1. Remove configurations that cannot fit.
        # 2. Remove non-positive-value configurations.
        # 3. Scale configuration values.
        # 4. Construct value-indexed DP table.
        # 5. Backtrack and select configurations.

        pass

    def get_selected_configurations(self):

        return self.selected_configurations