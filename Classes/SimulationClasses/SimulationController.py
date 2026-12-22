
import inspect
import time


class SimulationController:

    def __init__(
        self,
        edge_server,
        service_classes,
        request_generator,
        candidate_option_generator,
        resource_allocator,
        inference_executor,
        metrics_collector,
        fairness_manager,
        fasra,
        epoch_manager,
        cache_manager,
        cache_update_callback=None,
        cache_policy=None,
        verbose=True
    ):

        self.edge_server = edge_server
        self.service_classes = service_classes
        self.request_generator = request_generator
        self.candidate_option_generator = candidate_option_generator
        self.resource_allocator = resource_allocator
        self.inference_executor = inference_executor
        self.metrics_collector = metrics_collector
        self.fairness_manager = fairness_manager
        self.fasra = fasra
        self.epoch_manager = epoch_manager
        self.cache_manager = cache_manager

        self.cache_update_callback = cache_update_callback
        self.cache_policy = cache_policy
        self.verbose = bool(verbose)

        self.total_profit = 0.0
        self.simulation_results = []
        self.optimization_history = []

    # ==========================================
    # RUN SIMULATION
    # ==========================================

    def run_simulation(self, total_slots):

        if total_slots <= 0:
            raise ValueError("Total slots must be positive.")

        epoch_wall_time_s = 0.0
        epoch_latencies = []

        for slot in range(total_slots):

            if getattr(self, "verbose", True):
                print(f"\nProcessing slot {slot + 1}/{total_slots}")
            profit_before_slot = self.total_profit
            slot_wall_time_s = 0.0
            slot_latencies = []

            # Step 1: Cache optimization at epoch boundary.
            if self.epoch_manager.is_new_epoch():
                t_cache = time.perf_counter()
                self.update_cache()
                cache_elapsed = time.perf_counter() - t_cache
                epoch_wall_time_s += cache_elapsed
                slot_wall_time_s += cache_elapsed

            # Step 2: Generate incoming requests.
            requests = self.request_generator.generate_requests(slot)

            # Step 3: Process incoming requests.
            t_proc = time.perf_counter()
            self.process_requests(
                requests,
                profit_before_slot=profit_before_slot
            )
            processing_elapsed = time.perf_counter() - t_proc
            epoch_wall_time_s += processing_elapsed
            slot_wall_time_s += processing_elapsed

            for req in requests:
                if getattr(req, "actual_latency", None) is not None and req.is_completed:
                    epoch_latencies.append(req.actual_latency)
                    slot_latencies.append(req.actual_latency)
                    if hasattr(self.metrics_collector, "record_completed_response_time"):
                        self.metrics_collector.record_completed_response_time(req.actual_latency)

            # Record the true per-slot measurement independently of epoch totals.
            if hasattr(self.metrics_collector, "record_slot_timing"):
                self.metrics_collector.record_slot_timing(
                    wall_time_seconds=slot_wall_time_s,
                    request_latencies=slot_latencies,
                )

            # Step 4: Record slot-level results.
            self.record_results()

            # Step 5: Advance simulation time.
            self.epoch_manager.update_slot()

            if self.epoch_manager.is_new_epoch() or slot == total_slots - 1:
                if hasattr(self.metrics_collector, "record_epoch_timing"):
                    self.metrics_collector.record_epoch_timing(
                        wall_time_seconds=epoch_wall_time_s,
                        request_latencies=epoch_latencies,
                    )
                epoch_wall_time_s = 0.0
                epoch_latencies = []

        return self.get_simulation_summary()

    # ==========================================
    # CACHE PLACEMENT
    # ==========================================

    def update_cache(self):

        if self.cache_update_callback is None:
            return False

        prediction_data = self.cache_update_callback(
            self.epoch_manager.current_epoch
        )

        required_fields = (
            "configurations",
            "predicted_profit",
            "predicted_completions",
        )
        missing_fields = [
            field for field in required_fields if field not in prediction_data
        ]
        if missing_fields:
            raise KeyError(
                "Cache prediction callback is missing required field(s): "
                + ", ".join(missing_fields)
            )

        configurations = prediction_data["configurations"]
        predicted_profit = prediction_data["predicted_profit"]
        predicted_completions = prediction_data["predicted_completions"]
        installation_costs = prediction_data.get("installation_costs")
        eviction_costs = prediction_data.get("eviction_costs")

        fairness_queues = self.fairness_manager.get_all_queues()
        cache_policy = getattr(self, "cache_policy", None)

        if cache_policy is not None:
            previous_ids = [
                c.configuration_id
                for c in self.cache_manager.get_cached_configurations()
            ]
            select_params = inspect.signature(
                cache_policy.select_placement
            ).parameters
            supports_extra_keywords = any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in select_params.values()
            )
            policy_kwargs = {}
            for name, value in (
                ("predicted_profit", predicted_profit),
                ("predicted_completions", predicted_completions),
                ("installation_costs", installation_costs),
                ("eviction_costs", eviction_costs),
                ("previous_cached_configuration_ids", previous_ids),
            ):
                if supports_extra_keywords or name in select_params:
                    policy_kwargs[name] = value
            selected = cache_policy.select_placement(
                configurations, self.cache_manager.capacity, **policy_kwargs
            )
            transition = self.cache_manager.update_cache(selected)
            self.epoch_manager.last_selected_configurations = list(selected)
            self.epoch_manager.last_selected_value = 0.0
            self.epoch_manager.last_scaled_value = 0
            self.epoch_manager.last_cache_transition = transition
            self.epoch_manager.cache_placement_history.append({
                "epoch": self.epoch_manager.current_epoch,
                "slot": self.epoch_manager.current_slot,
                "selected_configuration_ids": [c.configuration_id for c in selected],
                "transition": transition,
                "policy": type(self.cache_policy).__name__,
            })
            result = selected
        else:
            result = self.epoch_manager.optimize_cache_placement(
                configurations=configurations,
                predicted_profit=predicted_profit,
                predicted_completions=predicted_completions,
                fairness_queues=fairness_queues,
                installation_costs=installation_costs,
                eviction_costs=eviction_costs,
            )
            transition = self.epoch_manager.last_cache_transition or {}
        replacement_cost = float(transition.get("replacement_cost", 0.0))
        if replacement_cost < 0:
            raise ValueError("Cache replacement cost cannot be negative.")
        if transition:
            self.total_profit -= replacement_cost
            if hasattr(self.metrics_collector, "record_cache_transition"):
                self.metrics_collector.record_cache_transition(transition)
            elif hasattr(self.metrics_collector, "record_cache_replacement_cost"):
                # Backward compatibility for lightweight test doubles.
                self.metrics_collector.record_cache_replacement_cost(replacement_cost)

        return result

    # ==========================================
    # PROCESS REQUESTS
    # ==========================================

    def process_requests(self, requests, profit_before_slot=None):

        if profit_before_slot is None:
            profit_before_slot = self.total_profit

        slot_arrivals = {
            sc.service_class_id: 0
            for sc in self.service_classes
        }

        slot_completions = {
            sc.service_class_id: 0
            for sc in self.service_classes
        }

        # Record request-side demand independently of cache hits. This avoids
        # the LRU/LFU cold-start feedback trap: an uncached configuration can
        # still accumulate demand history and become eligible next epoch.
        cached = self.cache_manager.get_cached_configurations()
        for request in requests:
            eligible_cached = any(
                request.is_configuration_eligible(c)
                for c in cached
            )
            self.metrics_collector.record_cache_hit(eligible_cached)
            policy = getattr(self, "cache_policy", None)
            if policy is not None:
                candidates = [
                    c for c in self.cache_update_callback(
                        self.epoch_manager.current_epoch
                    )["configurations"]
                    if request.is_configuration_eligible(c)
                ]
                if candidates:
                    # Demand is attributed to the lightest feasible variant;
                    # this is a deterministic proxy when request-to-variant
                    # demand telemetry is unavailable.
                    target = min(candidates, key=lambda c: (c.storage, str(c.configuration_id)))
                    policy.record_access(target.configuration_id)

        # Actual successfully allocated resources in this slot.
        actual_computation_used = 0.0
        actual_bandwidth_used = 0.0

        # --------------------------------------
        # No incoming requests
        # --------------------------------------

        if not requests:

            self.metrics_collector.record_slot_resource_utilization(
                selected_options=[],
                edge_server=self.edge_server,
                cache_manager=self.cache_manager,
                actual_computation=0.0,
                actual_bandwidth=0.0
            )

            self.fairness_manager.update_all_queues(
                slot_arrivals,
                slot_completions
            )

            self.metrics_collector.record_class_slot_metrics(
                slot_arrivals,
                slot_completions,
                self.fairness_manager.get_all_queues()
            )

            self.metrics_collector.record_slot_profit(
                self.total_profit - profit_before_slot
            )

            return

        # --------------------------------------
        # Step 1: Optimize using FASRA
        # --------------------------------------

        # FASRA accepts original ServiceRequest objects.
        # It generates CandidateOptions internally.

        selected_options, lower_bound, upper_bound = (
            self.fasra.optimize(requests)
        )

        candidate_options = self.fasra.get_candidate_options()

        # --------------------------------------
        # Step 2: Store optimization information
        # --------------------------------------

        self.optimization_history.append({

            "slot": self.epoch_manager.current_slot,

            "candidate_count": len(candidate_options),

            "selected_count": len(selected_options),

            "lower_bound": lower_bound,

            "upper_bound": upper_bound

        })

        selected_by_request = {
            option.request_id: option
            for option in selected_options
        }

        # --------------------------------------
        # Step 3: Process every incoming request
        # --------------------------------------

        for request in requests:

            class_id = request.service_class_id

            slot_arrivals[class_id] += 1

            self.metrics_collector.record_arrival()

            option = selected_by_request.get(
                request.request_id
            )

            # Request was not selected by FASRA.
            if option is None:

                self.metrics_collector.record_class_decision(
                    class_id,
                    "not_selected"
                )

                self.metrics_collector.record_rejection()

                continue

            # FASRA selected this request.
            self.metrics_collector.record_class_decision(
                class_id,
                "selected"
            )

            # ----------------------------------
            # Step 4: Allocate resources
            # ----------------------------------

            allocated = self.resource_allocator.allocate_resources(
                request=request,
                computation=option.compute_allocation,
                bandwidth=option.bandwidth_allocation
            )

            if not allocated:

                self.metrics_collector.record_class_decision(
                    class_id,
                    "allocation_failed"
                )

                self.metrics_collector.record_rejection()

                continue

            # Count only successfully allocated resources.
            actual_computation_used += option.compute_allocation
            actual_bandwidth_used += option.bandwidth_allocation

            try:

                # Step 5: Accept the request.
                request.mark_as_accepted(
                    option.configuration_id
                )

                self.metrics_collector.record_admission()

                self.metrics_collector.record_class_decision(
                    class_id,
                    "admitted"
                )

                # ----------------------------------
                # Step 6: Execute inference
                # ----------------------------------

                successful = self.inference_executor.execute_request(
                    request,
                    option.configuration
                )

                self.metrics_collector.record_execution(successful)

                # Record actual execution latency.
                # if request.actual_latency is not None:
                #
                #     self.metrics_collector.record_latency(
                #         request.actual_latency
                #     )

                # ----------------------------------
                # Step 7: Calculate actual profit
                # ----------------------------------

                if successful:

                    slot_completions[class_id] += 1
                    cache_policy = getattr(self, "cache_policy", None)
                    if cache_policy is not None:
                        cache_policy.record_access(option.configuration_id)

                    reservation_price = (
                        request.get_reservation_price(
                            option.configuration_id
                        )
                    )

                    resource_cost = (
                        self.edge_server.compute_cost
                        * option.compute_allocation
                        +
                        self.edge_server.bandwidth_cost
                        * option.bandwidth_allocation
                    )

                    actual_profit = (
                        reservation_price - resource_cost
                    )

                    self.total_profit += actual_profit

                    self.metrics_collector.record_profit(
                        actual_profit
                    )

            finally:

                # Always release allocated resources.
                self.resource_allocator.release_resources(
                    request
                )

        # --------------------------------------
        # Step 8: Record resource utilization
        # --------------------------------------

        self.metrics_collector.record_slot_resource_utilization(
            selected_options=selected_options,
            edge_server=self.edge_server,
            cache_manager=self.cache_manager,
            actual_computation=actual_computation_used,
            actual_bandwidth=actual_bandwidth_used
        )

        # --------------------------------------
        # Step 9: Update fairness queues
        # --------------------------------------

        self.fairness_manager.update_all_queues(
            slot_arrivals,
            slot_completions
        )

        self.metrics_collector.record_class_slot_metrics(
            slot_arrivals,
            slot_completions,
            self.fairness_manager.get_all_queues()
        )

        # --------------------------------------
        # Step 10: Record slot profit
        # --------------------------------------

        slot_profit = self.total_profit - profit_before_slot

        self.metrics_collector.record_slot_profit(
            slot_profit
        )

    # ==========================================
    # RECORD RESULTS
    # ==========================================

    def record_results(self):

        result = {

            "slot": self.epoch_manager.current_slot,

            "total_profit": self.total_profit,

            "fairness_queues": (
                self.fairness_manager.get_all_queues()
            ),

            "metrics": self.metrics_collector.get_summary()

        }

        self.simulation_results.append(result)

    # ==========================================
    # FINAL SIMULATION SUMMARY
    # ==========================================

    def get_simulation_summary(self):

        metrics = self.metrics_collector.get_summary()
        execution_stats = self.inference_executor.get_execution_statistics()
        metrics["slot_deadline_failures"] = execution_stats.get("slot_deadline_failures", 0)
        metrics["request_deadline_failures"] = execution_stats.get("request_deadline_failures", 0)
        executed = execution_stats.get("total_executed", 0)
        metrics["slot_completion_ratio"] = (
            max(0.0, 1.0 - metrics["slot_deadline_failures"] / executed)
            if executed else 0.0
        )

        return {

            "total_slots": len(self.simulation_results),

            "total_profit": self.total_profit,

            "metrics": metrics,

            "fairness_queues": (
                self.fairness_manager.get_all_queues()
            ),

            "execution_statistics": (
                self.inference_executor.get_execution_statistics()
            ),

            "optimization_history": self.optimization_history

        }
