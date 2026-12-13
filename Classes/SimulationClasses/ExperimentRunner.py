class ExperimentRunner:

    def __init__(self, simulation_parameters,
                 number_of_runs):

        self.simulation_parameters = simulation_parameters

        self.number_of_runs = number_of_runs

        self.algorithm_results = {}

    def run_algorithm(self, algorithm_name):

        pass

    def run_all_baselines(self):

        algorithms = [
            "FPTAS-FACC + FASRA",
            "LRU + FASRA",
            "LFU + FASRA",
            "FPTAS-FACC + POS",
            "FPTAS-FACC + GRA"
        ]

        for algorithm in algorithms:

            self.algorithm_results[algorithm] = (
                self.run_algorithm(algorithm)
            )

    def compare_results(self):

        pass