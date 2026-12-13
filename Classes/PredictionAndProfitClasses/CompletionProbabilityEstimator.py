class CompletionProbabilityEstimator:

    def __init__(self, alpha_prior, beta_prior):

        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior

        self.successful_completions = {}
        self.failed_completions = {}

    def record_result(self, configuration_id, successful):

        if configuration_id not in self.successful_completions:

            self.successful_completions[configuration_id] = 0
            self.failed_completions[configuration_id] = 0

        if successful:
            self.successful_completions[configuration_id] += 1
        else:
            self.failed_completions[configuration_id] += 1

    def calculate_probability(self, configuration_id):

        success = self.successful_completions.get(
            configuration_id, 0
        )

        failure = self.failed_completions.get(
            configuration_id, 0
        )

        probability = (
            self.alpha_prior + success
        ) / (
            self.alpha_prior + self.beta_prior
            + success + failure
        )

        return probability