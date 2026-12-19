class CachePolicyManager:

    def __init__(self, policy_name, configuration_cache):

        self.policy_name = policy_name
        self.configuration_cache = configuration_cache

        self.policy = None

    def set_policy(self, policy):

        self.policy = policy

    def update_cache(self, configurations):

        if self.policy is None:
            raise ValueError("Cache policy not selected")

        self.policy.update_cache(configurations)