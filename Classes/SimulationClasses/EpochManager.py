import inspect

class EpochManager:
    """Coordinate epoch-level cache optimization and placement updates."""

    def __init__(self, epoch_length, fptas_optimizer=None,
                 configuration_cache=None):
        if epoch_length <= 0:
            raise ValueError("Epoch length must be positive.")

        self.epoch_length = epoch_length
        self.current_epoch = 0
        self.current_slot = 0
        self.fptas_optimizer = fptas_optimizer
        # Accept CacheManager (preferred) or ConfigurationCache for tests and
        # older callers.
        self.configuration_cache = configuration_cache

        self.last_selected_configurations = []
        self.last_selected_value = 0.0
        self.last_scaled_value = 0
        self.last_cache_transition = None
        self.cache_placement_history = []

    def is_new_epoch(self):
        return self.current_slot % self.epoch_length == 0

    def _get_previous_cached_ids(self):
        if hasattr(self.configuration_cache, "get_cached_configurations"):
            cached = self.configuration_cache.get_cached_configurations()
        elif hasattr(self.configuration_cache, "edge_server"):
            cached = self.configuration_cache.edge_server.get_all_cached_configurations()
        else:
            cached = []
        return [config.configuration_id for config in cached]

    def optimize_cache_placement(
        self,
        configurations,
        predicted_profit,
        predicted_completions,
        fairness_queues,
        installation_costs=None,
        eviction_costs=None,
    ):
        """Optimize and atomically apply a placement at an epoch boundary.

        The current cache state is captured before optimization and supplied to
        FPTAS-FACC so its install/eviction adjustments are based on the previous
        epoch's placement. Cost dictionaries are estimates supplied by the
        prediction/cost model; this class does not invent them.
        """
        if not self.is_new_epoch():
            raise RuntimeError(
                "Cache placement can only be optimized at an epoch boundary."
            )
        if self.fptas_optimizer is None:
            raise RuntimeError("FPTAS optimizer is not configured.")
        if self.configuration_cache is None:
            raise RuntimeError("Cache manager/cache is not configured.")

        previous_ids = self._get_previous_cached_ids()
        optimize_parameters = inspect.signature(
            self.fptas_optimizer.optimize
        ).parameters
        supports_extra_keywords = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in optimize_parameters.values()
        )
        optimizer_kwargs = {}
        for name, value in (
            ("previous_cached_configuration_ids", previous_ids),
            ("installation_costs", installation_costs),
            ("eviction_costs", eviction_costs),
        ):
            if supports_extra_keywords or name in optimize_parameters:
                optimizer_kwargs[name] = value

        selected, selected_value, scaled_value = self.fptas_optimizer.optimize(
            configurations,
            predicted_profit,
            predicted_completions,
            fairness_queues,
            **optimizer_kwargs,
        )

        if hasattr(self.configuration_cache, "update_cache"):
            transition = self.configuration_cache.update_cache(selected)
        elif hasattr(self.configuration_cache, "apply_placement"):
            self.configuration_cache.apply_placement(selected)
            transition = None
        else:
            raise TypeError(
                "configuration_cache must provide update_cache() or "
                "apply_placement()."
            )

        self.last_selected_configurations = list(selected)
        self.last_selected_value = selected_value
        self.last_scaled_value = scaled_value
        self.last_cache_transition = transition
        self.cache_placement_history.append({
            "epoch": self.current_epoch,
            "slot": self.current_slot,
            "previous_configuration_ids": sorted(previous_ids, key=str),
            "selected_configuration_ids": [
                config.configuration_id for config in selected
            ],
            "selected_value": selected_value,
            "scaled_value": scaled_value,
            "transition": transition,
        })

        return selected, selected_value, scaled_value

    def update_slot(self):
        self.current_slot += 1
        if self.current_slot % self.epoch_length == 0:
            self.update_epoch()

    def update_epoch(self):
        self.current_epoch += 1

    def get_epoch_status(self):
        return {
            "current_epoch": self.current_epoch,
            "current_slot": self.current_slot,
            "epoch_length": self.epoch_length,
            "is_new_epoch": self.is_new_epoch(),
            "cached_configuration_ids": [
                config.configuration_id
                for config in self.last_selected_configurations
            ],
            "selected_value": self.last_selected_value,
            "scaled_value": self.last_scaled_value,
            "last_cache_transition": self.last_cache_transition,
            "cache_placement_count": len(self.cache_placement_history),
        }
