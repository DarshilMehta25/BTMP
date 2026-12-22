
class MetricsCollector:

    def __init__(self):

        # Overall request statistics
        self.total_requests = 0
        self.admitted_requests = 0
        self.rejected_requests = 0

        # Execution statistics
        self.executed_requests = 0
        self.successful_requests = 0
        self.execution_failures = 0

        # Profit
        self.total_profit = 0.0
        self.total_cache_replacement_cost = 0.0
        self.cache_installations = 0
        self.cache_evictions = 0
        self.cache_updates = 0
        self.cache_replacement_events = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_cost_breakdown = {
            "download": 0.0, "installation": 0.0,
            "eviction": 0.0, "interruption": 0.0,
        }
        self.cache_replacement_cost_history = []
        self.simulation_profit_history = []
        self.slot_profit_history = []

        # Actual resource utilization
        self.compute_utilization = []
        self.bandwidth_utilization = []
        self.cache_utilization = []

        # Planned resource utilization
        self.planned_compute_utilization = []
        self.planned_bandwidth_utilization = []

        # Class-wise cumulative statistics
        self.class_arrivals = {}
        self.class_completions = {}
        self.class_completion_ratios = {}

        # Class-wise optimization decisions
        self.class_selected = {}
        self.class_not_selected = {}
        self.class_admitted = {}
        self.class_allocation_failed = {}

        # Per-slot class-wise history
        self.class_arrival_history = []
        self.class_completion_history = []
        self.class_completion_ratio_history = []

        self.class_selected_history = []
        self.class_not_selected_history = []
        self.class_admitted_history = []
        self.class_allocation_failed_history = []

        # Fairness queue history
        self.fairness_queue_history = []

        # Actual execution latency samples
        # self.average_latency = []

        # Per-epoch timing retained for the existing assumed result table.
        self.epoch_algorithm_runtime_ms = []
        self.epoch_service_time_s = []

        # Per-slot timing used by time-resolution plots.
        self.slot_algorithm_runtime_ms = []
        self.slot_service_time_s = []
        self.completed_response_time_units = []
        self.completed_response_time_units = []

    # ==========================================
    # REQUEST METRICS
    # ==========================================

    def record_arrival(self):
        self.total_requests += 1

    def record_admission(self):
        self.admitted_requests += 1

    def record_rejection(self):
        self.rejected_requests += 1

    def record_execution(self, successful):

        self.executed_requests += 1

        if successful:
            self.successful_requests += 1
        else:
            self.execution_failures += 1

    def calculate_success_ratio(self):

        if self.total_requests == 0:
            return 0.0

        return self.successful_requests / self.total_requests

    def calculate_admission_ratio(self):

        if self.total_requests == 0:
            return 0.0

        return self.admitted_requests / self.total_requests

    def calculate_execution_success_ratio(self):

        if self.executed_requests == 0:
            return 0.0

        return self.successful_requests / self.executed_requests

    # ==========================================
    # CLASS-WISE DECISION METRICS
    # ==========================================

    def record_class_decision(self, class_id, decision):

        decision_counters = {
            "selected": self.class_selected,
            "not_selected": self.class_not_selected,
            "admitted": self.class_admitted,
            "allocation_failed": self.class_allocation_failed
        }

        if decision not in decision_counters:
            raise ValueError(f"Unknown class decision: {decision}")

        for counters in decision_counters.values():
            counters.setdefault(class_id, 0)

        decision_counters[decision][class_id] += 1

    # ==========================================
    # CLASS-WISE FAIRNESS METRICS
    # ==========================================

    def record_class_slot_metrics(
        self,
        slot_arrivals,
        slot_completions,
        fairness_queues
    ):

        slot_ratios = {}

        for class_id, arrivals in slot_arrivals.items():

            completions = slot_completions.get(class_id, 0)

            if arrivals < 0 or completions < 0:
                raise ValueError("Class counts cannot be negative.")

            if completions > arrivals:
                raise ValueError(
                    "Class completions cannot exceed arrivals."
                )

            self.class_arrivals.setdefault(class_id, 0)
            self.class_completions.setdefault(class_id, 0)
            self.class_completion_ratios.setdefault(class_id, 0.0)

            self.class_arrivals[class_id] += arrivals
            self.class_completions[class_id] += completions

            total_arrivals = self.class_arrivals[class_id]
            total_completions = self.class_completions[class_id]

            ratio = (
                total_completions / total_arrivals
                if total_arrivals > 0 else 0.0
            )

            self.class_completion_ratios[class_id] = ratio
            slot_ratios[class_id] = ratio

        self.class_arrival_history.append(dict(slot_arrivals))
        self.class_completion_history.append(dict(slot_completions))
        self.class_completion_ratio_history.append(slot_ratios.copy())

        self.fairness_queue_history.append(fairness_queues.copy())

        self.class_selected_history.append(self.class_selected.copy())
        self.class_not_selected_history.append(
            self.class_not_selected.copy()
        )
        self.class_admitted_history.append(self.class_admitted.copy())
        self.class_allocation_failed_history.append(
            self.class_allocation_failed.copy()
        )

    # ==========================================
    # PROFIT METRICS
    # ==========================================

    def record_profit(self, profit):

        profit = float(profit)

        self.total_profit += profit
        self.simulation_profit_history.append(profit)

    def record_cache_transition(self, transition):
        """Record actual cache changes and their realized cost breakdown."""
        transition = transition or {}
        installed = len(transition.get("installed_configuration_ids", []))
        evicted = len(transition.get("evicted_configuration_ids", []))
        self.cache_installations += installed
        self.cache_evictions += evicted
        self.cache_replacement_events += installed + evicted
        self.cache_updates += 1
        cost = float(transition.get("replacement_cost", 0.0))
        if cost < 0:
            raise ValueError("Cache replacement cost cannot be negative.")
        self.total_cache_replacement_cost += cost
        self.total_profit -= cost
        breakdown = transition.get("cost_breakdown", {}) or {}
        for component in self.cache_cost_breakdown:
            self.cache_cost_breakdown[component] += float(breakdown.get(component, 0.0))
        self.cache_replacement_cost_history.append(cost)

    def record_cache_hit(self, hit):
        if hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1

    def record_slot_profit(self, profit):

        self.slot_profit_history.append(float(profit))

    def calculate_average_profit(self):

        if not self.simulation_profit_history:
            return 0.0

        return (
            sum(self.simulation_profit_history)
            / len(self.simulation_profit_history)
        )

    # ==========================================
    # RESOURCE UTILIZATION
    # ==========================================

    def record_slot_resource_utilization(
        self,
        selected_options,
        edge_server,
        cache_manager,
        actual_computation=None,
        actual_bandwidth=None
    ):

        # Planned resource usage from FASRA
        planned_computation = sum(
            option.compute_allocation
            for option in selected_options
        )

        planned_bandwidth = sum(
            option.bandwidth_allocation
            for option in selected_options
        )

        if planned_computation > edge_server.computation:
            raise ValueError(
                "Planned computation exceeds server capacity."
            )

        if planned_bandwidth > edge_server.bandwidth:
            raise ValueError(
                "Planned bandwidth exceeds server capacity."
            )

        # Store planned utilization separately
        planned_compute_ratio = (
            planned_computation / edge_server.computation
            if edge_server.computation > 0 else 0.0
        )

        planned_bandwidth_ratio = (
            planned_bandwidth / edge_server.bandwidth
            if edge_server.bandwidth > 0 else 0.0
        )

        self.planned_compute_utilization.append(
            planned_compute_ratio
        )

        self.planned_bandwidth_utilization.append(
            planned_bandwidth_ratio
        )

        # Actual usage must be supplied by SimulationController.
        # Until then, do not silently treat planned usage as actual.
        if actual_computation is None or actual_bandwidth is None:
            actual_computation = 0.0
            actual_bandwidth = 0.0

        if actual_computation < 0 or actual_bandwidth < 0:
            raise ValueError(
                "Actual resource usage cannot be negative."
            )

        if actual_computation > edge_server.computation:
            raise ValueError(
                "Actual computation exceeds server capacity."
            )

        if actual_bandwidth > edge_server.bandwidth:
            raise ValueError(
                "Actual bandwidth exceeds server capacity."
            )

        actual_compute_ratio = (
            actual_computation / edge_server.computation
            if edge_server.computation > 0 else 0.0
        )

        actual_bandwidth_ratio = (
            actual_bandwidth / edge_server.bandwidth
            if edge_server.bandwidth > 0 else 0.0
        )

        self.compute_utilization.append(actual_compute_ratio)
        self.bandwidth_utilization.append(actual_bandwidth_ratio)

        cache_utilization = (
            cache_manager.get_used_storage() / cache_manager.capacity
            if cache_manager.capacity > 0 else 0.0
        )

        self.cache_utilization.append(cache_utilization)

    # ==========================================
    # UTILIZATION AVERAGES
    # ==========================================

    def calculate_average_compute_utilization(self):

        if not self.compute_utilization:
            return 0.0

        return sum(self.compute_utilization) / len(
            self.compute_utilization
        )

    def calculate_average_bandwidth_utilization(self):

        if not self.bandwidth_utilization:
            return 0.0

        return sum(self.bandwidth_utilization) / len(
            self.bandwidth_utilization
        )

    def calculate_average_cache_utilization(self):

        if not self.cache_utilization:
            return 0.0

        return sum(self.cache_utilization) / len(
            self.cache_utilization
        )

    def calculate_average_planned_compute_utilization(self):

        if not self.planned_compute_utilization:
            return 0.0

        return sum(self.planned_compute_utilization) / len(
            self.planned_compute_utilization
        )

    def calculate_average_planned_bandwidth_utilization(self):

        if not self.planned_bandwidth_utilization:
            return 0.0

        return sum(self.planned_bandwidth_utilization) / len(
            self.planned_bandwidth_utilization
        )

    def record_epoch_timing(self, wall_time_seconds, request_latencies):
        """Record wall-clock algorithm time and mean simulated service time for an epoch."""
        wall_time_seconds = float(wall_time_seconds)
        if wall_time_seconds < 0:
            raise ValueError("Epoch wall time cannot be negative.")
        self.epoch_algorithm_runtime_ms.append(wall_time_seconds * 1000.0)

        latencies = [float(x) for x in request_latencies]
        if any(x < 0 for x in latencies):
            raise ValueError("Request latencies cannot be negative.")
        if latencies:
            self.epoch_service_time_s.append(sum(latencies) / len(latencies))

    def record_slot_timing(self, wall_time_seconds, request_latencies):
        """Record algorithm wall-clock runtime and mean request service time for one slot."""
        wall_time_seconds = float(wall_time_seconds)
        if wall_time_seconds < 0:
            raise ValueError("Slot wall time cannot be negative.")
        self.slot_algorithm_runtime_ms.append(wall_time_seconds * 1000.0)

        latencies = [float(x) for x in request_latencies]
        if any(x < 0 for x in latencies):
            raise ValueError("Request latencies cannot be negative.")
        # A slot with no completed requests has no defined mean service time.
        if latencies:
            self.slot_service_time_s.append(sum(latencies) / len(latencies))

    def calculate_mean_slot_algorithm_runtime_ms(self):
        if not self.slot_algorithm_runtime_ms:
            return 0.0
        return sum(self.slot_algorithm_runtime_ms) / len(self.slot_algorithm_runtime_ms)

    def calculate_mean_slot_service_time_s(self):
        if not self.slot_service_time_s:
            return 0.0
        return sum(self.slot_service_time_s) / len(self.slot_service_time_s)

    def calculate_mean_epoch_algorithm_runtime_ms(self):
        if not self.epoch_algorithm_runtime_ms:
            return 0.0
        return sum(self.epoch_algorithm_runtime_ms) / len(self.epoch_algorithm_runtime_ms)

    def calculate_mean_epoch_service_time_s(self):
        if not self.epoch_service_time_s:
            return 0.0
        return sum(self.epoch_service_time_s) / len(self.epoch_service_time_s)

    # ==========================================
    # SUMMARY
    # ==========================================

    def record_completed_response_time(self, latency_units):
        latency_units = float(latency_units)
        if latency_units < 0:
            raise ValueError("Response time cannot be negative.")
        self.completed_response_time_units.append(latency_units)

    def calculate_response_time_summary(self, seconds_per_unit=0.1):
        import numpy as np
        values = np.asarray(self.completed_response_time_units, dtype=float)
        if values.size == 0:
            return {"mean_response_time_ms": 0.0, "p95_response_time_ms": 0.0,
                    "response_time_sample_count": 0, "slot_completion_ratio": 0.0}
        return {
            "mean_response_time_ms": float(values.mean() * seconds_per_unit * 1000.0),
            "p95_response_time_ms": float(np.percentile(values, 95) * seconds_per_unit * 1000.0),
            "response_time_sample_count": int(values.size),
            "slot_completion_ratio": 0.0,
        }

    def get_summary(self):

        return {

            "total_requests": self.total_requests,
            "admitted_requests": self.admitted_requests,
            "rejected_requests": self.rejected_requests,

            "executed_requests": self.executed_requests,
            "successful_requests": self.successful_requests,
            "execution_failures": self.execution_failures,

            "admission_ratio": self.calculate_admission_ratio(),
            "overall_success_ratio": self.calculate_success_ratio(),
            "execution_success_ratio":
                self.calculate_execution_success_ratio(),

            "total_profit": self.total_profit,
            "total_cache_replacement_cost": self.total_cache_replacement_cost,
            "cache_installations": self.cache_installations,
            "cache_evictions": self.cache_evictions,
            "cache_updates": self.cache_updates,
            "cache_replacement_events": self.cache_replacement_events,
            "cache_replacement_rate_per_epoch": (
                self.cache_replacement_events / self.cache_updates
                if self.cache_updates else 0.0
            ),
            "cache_hit_ratio": (
                self.cache_hits / (self.cache_hits + self.cache_misses)
                if (self.cache_hits + self.cache_misses) else 0.0
            ),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_cost_download": self.cache_cost_breakdown["download"],
            "cache_cost_installation": self.cache_cost_breakdown["installation"],
            "cache_cost_eviction": self.cache_cost_breakdown["eviction"],
            "cache_cost_interruption": self.cache_cost_breakdown["interruption"],

            "average_profit_per_recorded_completion":
                self.calculate_average_profit(),

            # "average_latency": self.calculate_average_latency(),
            "mean_epoch_algorithm_runtime_ms":
                self.calculate_mean_epoch_algorithm_runtime_ms(),
            "mean_epoch_service_time_s":
                self.calculate_mean_epoch_service_time_s(),

            # Per-slot timing for plots; epoch fields above remain unchanged.
            "mean_slot_algorithm_runtime_ms":
                self.calculate_mean_slot_algorithm_runtime_ms(),
            "mean_slot_service_time_s":
                self.calculate_mean_slot_service_time_s(),
            **self.calculate_response_time_summary(),

            # Actual resource utilization
            "average_compute_utilization":
                self.calculate_average_compute_utilization(),

            "average_bandwidth_utilization":
                self.calculate_average_bandwidth_utilization(),

            "average_cache_utilization":
                self.calculate_average_cache_utilization(),

            # Planned resource utilization
            "average_planned_compute_utilization":
                self.calculate_average_planned_compute_utilization(),

            "average_planned_bandwidth_utilization":
                self.calculate_average_planned_bandwidth_utilization(),

            "class_arrivals": self.class_arrivals.copy(),
            "class_completions": self.class_completions.copy(),
            "class_completion_ratios":
                self.class_completion_ratios.copy(),

            "class_selected": self.class_selected.copy(),
            "class_not_selected": self.class_not_selected.copy(),
            "class_admitted": self.class_admitted.copy(),
            "class_allocation_failed":
                self.class_allocation_failed.copy()
        }
