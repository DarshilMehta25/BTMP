class LRUCacheBaseline:

    def __init__(self, configuration_cache):

        self.configuration_cache = configuration_cache

        self.access_history = {}

    def record_access(self, configuration_id, current_slot):

        self.access_history[configuration_id] = current_slot

    def select_victim(self):

        if not self.access_history:
            return None

        return min(
            self.access_history,
            key=self.access_history.get
        )

    def update_cache(self, new_configurations):

        pass