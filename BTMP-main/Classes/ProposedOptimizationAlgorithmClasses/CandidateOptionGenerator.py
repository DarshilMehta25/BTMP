from itertools import product
from math import isfinite

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOption import (
    CandidateOption
)
from Classes.RequestAndCommunicationClasses.LatencyCalculator import (
    LatencyCalculator
)


class CandidateOptionGenerator:
    """Generate deadline-feasible request/configuration/resource options.

    Allocation choices can be supplied either as explicit ``(compute,
    bandwidth)`` pairs through ``allocation_levels`` or as independent
    compute and bandwidth levels through ``compute_levels`` and
    ``bandwidth_levels``. The latter creates their Cartesian product.

    The allocation values are experimental inputs. This class does not
    assume that any particular grid is specified by the research paper.
    """

    def __init__(
        self,
        edge_server,
        fairness_manager,
        control_parameter,
        allocation_levels=None,
        overhead=0.0,
        *,
        compute_levels=None,
        bandwidth_levels=None,
        include_fairness_queue=True
    ):
        if not isfinite(control_parameter) or control_parameter <= 0:
            raise ValueError(
                "Control parameter V must be positive and finite."
            )

        if not isfinite(overhead) or overhead < 0:
            raise ValueError(
                "Inference overhead must be nonnegative and finite."
            )

        explicit_pairs_supplied = allocation_levels is not None
        independent_levels_supplied = (
            compute_levels is not None or bandwidth_levels is not None
        )

        if explicit_pairs_supplied and independent_levels_supplied:
            raise ValueError(
                "Provide allocation_levels OR both compute_levels and "
                "bandwidth_levels, not both."
            )

        if independent_levels_supplied:
            if compute_levels is None or bandwidth_levels is None:
                raise ValueError(
                    "Both compute_levels and bandwidth_levels are required."
                )
            allocation_levels = list(product(
                compute_levels, bandwidth_levels
            ))

        if not allocation_levels:
            raise ValueError(
                "Allocation levels cannot be empty."
            )

        validated_levels = []
        seen_levels = set()

        for level in allocation_levels:
            if len(level) != 2:
                raise ValueError(
                    "Each allocation level must contain "
                    "(compute, bandwidth)."
                )

            compute, bandwidth = level

            if (
                not isfinite(compute)
                or not isfinite(bandwidth)
                or compute <= 0
                or bandwidth <= 0
            ):
                raise ValueError(
                    "Compute and bandwidth allocations must be "
                    "positive and finite."
                )

            pair = (compute, bandwidth)
            if pair not in seen_levels:
                validated_levels.append(pair)
                seen_levels.add(pair)

        for name, value in (
            ("Compute cost", edge_server.compute_cost),
            ("Bandwidth cost", edge_server.bandwidth_cost)
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(
                    f"{name} must be nonnegative and finite."
                )

        if (
            not isfinite(edge_server.computation)
            or edge_server.computation <= 0
            or not isfinite(edge_server.bandwidth)
            or edge_server.bandwidth <= 0
        ):
            raise ValueError(
                "Edge-server compute and bandwidth capacities must be "
                "positive and finite."
            )

        self.edge_server = edge_server
        self.fairness_manager = fairness_manager
        self.control_parameter = control_parameter
        self.allocation_levels = validated_levels
        self.overhead = overhead
        self.include_fairness_queue = bool(include_fairness_queue)
        self.last_generation_diagnostics = self._empty_diagnostics()

    @staticmethod
    def _empty_diagnostics():
        return {
            "requests_processed": 0,
            "requests_without_accuracy_feasible_configuration": 0,
            "accuracy_feasible_configurations": 0,
            "allocation_pairs_examined": 0,
            "rejected_by_compute_capacity": 0,
            "rejected_by_bandwidth_capacity": 0,
            "rejected_by_deadline": 0,
            "generated_options": 0
        }

    def generate_options(self, requests):
        """Return all feasible candidate options for the supplied requests."""
        candidate_options = []
        diagnostics = self._empty_diagnostics()

        cached_configurations = (
            self.edge_server.get_all_cached_configurations()
        )

        for request in requests:
            diagnostics["requests_processed"] += 1

            if not isfinite(request.deadline) or request.deadline <= 0:
                raise ValueError(
                    f"Request {request.request_id} deadline must be "
                    "positive and finite."
                )

            feasible_configurations = [
                configuration
                for configuration in cached_configurations
                if (
                    configuration.service_class_id
                    == request.service_class_id
                    and configuration.accuracy >= request.minimum_accuracy
                )
            ]

            if not feasible_configurations:
                diagnostics[
                    "requests_without_accuracy_feasible_configuration"
                ] += 1
                continue

            diagnostics["accuracy_feasible_configurations"] += len(
                feasible_configurations
            )

            fairness_queue = (
                self.fairness_manager.get_queue(request.service_class_id)
                if self.include_fairness_queue else 0.0
            )

            if not isfinite(fairness_queue) or fairness_queue < 0:
                raise ValueError(
                    "Fairness queue must be nonnegative and finite."
                )

            for configuration in feasible_configurations:
                reservation_price = request.get_reservation_price(
                    configuration.configuration_id
                )

                if (
                    not isfinite(reservation_price)
                    or reservation_price < 0
                ):
                    raise ValueError(
                        "Reservation price must be nonnegative and finite."
                    )

                for compute, bandwidth in self.allocation_levels:
                    diagnostics["allocation_pairs_examined"] += 1

                    if compute > self.edge_server.computation:
                        diagnostics["rejected_by_compute_capacity"] += 1
                        continue

                    if bandwidth > self.edge_server.bandwidth:
                        diagnostics["rejected_by_bandwidth_capacity"] += 1
                        continue

                    latency = LatencyCalculator.calculate_latency(
                        request=request,
                        configuration=configuration,
                        compute_allocation=compute,
                        bandwidth_allocation=bandwidth,
                        overhead=self.overhead
                    )

                    if latency > request.deadline:
                        diagnostics["rejected_by_deadline"] += 1
                        continue

                    resource_cost = (
                        self.edge_server.compute_cost * compute
                        + self.edge_server.bandwidth_cost * bandwidth
                    )

                    reward = (
                        self.control_parameter * reservation_price
                        + fairness_queue
                        - self.control_parameter * resource_cost
                    )

                    if not isfinite(reward):
                        raise ValueError(
                            "Generated candidate reward must be finite."
                        )

                    candidate_options.append(
                        CandidateOption(
                            request=request,
                            configuration=configuration,
                            compute_allocation=compute,
                            bandwidth_allocation=bandwidth,
                            reward=reward
                        )
                    )

        diagnostics["generated_options"] = len(candidate_options)
        self.last_generation_diagnostics = diagnostics
        return candidate_options

    def get_diagnostics(self):
        """Return diagnostics for the most recent generation call."""
        return self.last_generation_diagnostics.copy()
