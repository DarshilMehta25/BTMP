class LFUCacheBaseline:

    def __init__(self, configuration_cache):

        self.configuration_cache = configuration_cache

        self.access_frequency = {}

    def record_access(self, configuration_id):

        self.access_frequency[configuration_id] = (
            self.access_frequency.get(configuration_id, 0) + 1
        )

    def select_victim(self):

        if not self.access_frequency:
            return None

        return min(
            self.access_frequency,
            key=self.access_frequency.get
        )

    def update_cache(self, new_configurations):

        pass