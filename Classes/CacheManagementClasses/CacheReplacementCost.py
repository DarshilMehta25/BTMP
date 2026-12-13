"""Cache replacement cost model (paper Sections 3.4 and 5.3).

New installations incur download, installation-time, installation-energy,
and service-interruption costs. Evictions incur eviction costs. Numeric
coefficients and per-configuration measurements are experiment inputs; no
paper-unspecified values are silently fabricated.
"""


class CacheReplacementCost:
    def __init__(
        self,
        download_cost=0.0,
        installation_cost=0.0,
        eviction_cost=0.0,
        interruption_cost=0.0,
        *,
        download_unit_cost=None,
        installation_time_unit_cost=None,
        installation_energy_unit_cost=None,
    ):
        # Retain the old aggregate interface for compatibility.
        self.download_cost = self._nonnegative(download_cost, "download_cost")
        self.installation_cost = self._nonnegative(
            installation_cost, "installation_cost"
        )
        self.eviction_cost = self._nonnegative(eviction_cost, "eviction_cost")
        self.interruption_cost = self._nonnegative(
            interruption_cost, "interruption_cost"
        )
        self.download_unit_cost = self._optional_nonnegative(
            download_unit_cost, "download_unit_cost"
        )
        self.installation_time_unit_cost = self._optional_nonnegative(
            installation_time_unit_cost, "installation_time_unit_cost"
        )
        self.installation_energy_unit_cost = self._optional_nonnegative(
            installation_energy_unit_cost, "installation_energy_unit_cost"
        )
        self.last_breakdown = {
            "download": self.download_cost,
            "installation": self.installation_cost,
            "eviction": self.eviction_cost,
            "interruption": self.interruption_cost,
            "total": self.calculate_total_cost(),
        }

    @staticmethod
    def _nonnegative(value, name):
        value = float(value)
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")
        return value

    @classmethod
    def _optional_nonnegative(cls, value, name):
        return None if value is None else cls._nonnegative(value, name)

    @staticmethod
    def _value(item, key, default=0.0):
        value = item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)
        value = float(value)
        if value < 0:
            raise ValueError(f"{key} cannot be negative.")
        return value

    def calculate_total_cost(self):
        return (
            self.download_cost + self.installation_cost
            + self.eviction_cost + self.interruption_cost
        )

    def calculate_configuration_costs(self, configurations):
        """Return per-ID installation and eviction cost maps for FPTAS-FACC."""
        installation_costs, eviction_costs = {}, {}
        for config in configurations:
            config_id = config.configuration_id
            download = (
                self.download_unit_cost * self._value(config, "download_size", config.storage)
                if self.download_unit_cost is not None else 0.0
            )
            install_time = (
                self.installation_time_unit_cost * self._value(config, "installation_time")
                if self.installation_time_unit_cost is not None else 0.0
            )
            install_energy = (
                self.installation_energy_unit_cost * self._value(config, "installation_energy")
                if self.installation_energy_unit_cost is not None else 0.0
            )
            interruption = self._value(config, "interruption_loss")
            installation_costs[config_id] = (
                download + install_time + install_energy + interruption
            )
            eviction_costs[config_id] = self._value(config, "eviction_cost")
        return installation_costs, eviction_costs

    def calculate_epoch_cost(self, newly_installed, evicted):
        """Calculate the realized replacement cost for a cache transition."""
        install_items = list(newly_installed)
        evicted_items = list(evicted)
        all_configs = install_items + evicted_items
        install_map, eviction_map = self.calculate_configuration_costs(all_configs)
        install_ids = {
            item.get("configuration_id") if isinstance(item, dict)
            else getattr(item, "configuration_id", None)
            for item in install_items
        }
        evict_ids = {
            item.get("configuration_id") if isinstance(item, dict)
            else getattr(item, "configuration_id", None)
            for item in evicted_items
        }
        # If caller supplied plain dictionaries without IDs, calculate the
        # components directly rather than relying on an ID lookup.
        if None in install_ids or None in evict_ids:
            install_total = sum(
                (self.download_unit_cost or 0.0) * self._value(x, "download_size", self._value(x, "storage_size"))
                + (self.installation_time_unit_cost or 0.0) * self._value(x, "installation_time")
                + (self.installation_energy_unit_cost or 0.0) * self._value(x, "installation_energy")
                + self._value(x, "interruption_loss")
                for x in install_items
            )
            eviction_total = sum(self._value(x, "eviction_cost") for x in evicted_items)
        else:
            install_total = sum(install_map[i] for i in install_ids)
            eviction_total = sum(eviction_map[i] for i in evict_ids)
        self.last_breakdown = {
            "download": sum(
                (self.download_unit_cost or 0.0) * self._value(x, "download_size", self._value(x, "storage_size"))
                for x in install_items
            ),
            "installation": sum(
                (self.installation_time_unit_cost or 0.0) * self._value(x, "installation_time")
                + (self.installation_energy_unit_cost or 0.0) * self._value(x, "installation_energy")
                for x in install_items
            ),
            "eviction": eviction_total,
            "interruption": sum(self._value(x, "interruption_loss") for x in install_items),
            "total": install_total + eviction_total,
        }
        return self.last_breakdown["total"]

    def get_last_breakdown(self):
        return dict(self.last_breakdown)
