
from math import isfinite


class PrimalFeasibilityRepair:

    def __init__(self, compute_capacity, bandwidth_capacity):

        if (
            not isfinite(compute_capacity)
            or not isfinite(bandwidth_capacity)
            or compute_capacity <= 0
            or bandwidth_capacity <= 0
        ):
            raise ValueError(
                "Resource capacities must be positive and finite."
            )

        self.compute_capacity = compute_capacity
        self.bandwidth_capacity = bandwidth_capacity

        self.diagnostics = {
            "repair_calls": 0,
            "phase1_options_removed": 0,
            "phase2_options_added": 0,
            "phase1_removal_calls": 0,
            "phase2_addition_calls": 0,
            "positive_candidates_examined": 0,
            "initially_feasible_candidates": 0,
            "blocked_by_compute": 0,
            "blocked_by_bandwidth": 0,
            "blocked_by_both_resources": 0,
            "remaining_compute_sum": 0.0,
            "remaining_bandwidth_sum": 0.0,
            "residual_capacity_samples": 0
        }

    # ==========================================
    # VALIDATION
    # ==========================================

    @staticmethod
    def validate_options(options):

        for option in options:

            if not isfinite(option.reward):
                raise ValueError("Option reward must be finite.")

            if (
                not isfinite(option.compute_allocation)
                or option.compute_allocation < 0
            ):
                raise ValueError(
                    "Compute allocation must be nonnegative and finite."
                )

            if (
                not isfinite(option.bandwidth_allocation)
                or option.bandwidth_allocation < 0
            ):
                raise ValueError(
                    "Bandwidth allocation must be nonnegative and finite."
                )

            if option.request_id is None:
                raise ValueError(
                    "Every option must have a request ID."
                )

    # ==========================================
    # RESOURCE USAGE
    # ==========================================

    def calculate_resource_usage(self, selected_options):

        total_compute = sum(
            option.compute_allocation
            for option in selected_options
        )

        total_bandwidth = sum(
            option.bandwidth_allocation
            for option in selected_options
        )

        return total_compute, total_bandwidth

    # ==========================================
    # NORMALIZED CAPACITY VIOLATION
    # ==========================================

    def calculate_violation(self, compute, bandwidth):

        compute_violation = (
            max(0.0, compute - self.compute_capacity)
            / self.compute_capacity
        )

        bandwidth_violation = (
            max(0.0, bandwidth - self.bandwidth_capacity)
            / self.bandwidth_capacity
        )

        return compute_violation + bandwidth_violation

    # ==========================================
    # FEASIBILITY
    # ==========================================

    def check_feasibility(self, selected_options):

        compute, bandwidth = self.calculate_resource_usage(
            selected_options
        )

        return (
            compute <= self.compute_capacity
            and bandwidth <= self.bandwidth_capacity
        )

    # ==========================================
    # PHASE I: REMOVE OPTIONS
    # ==========================================

    def remove_options_until_feasible(self, selected):

        self.diagnostics["phase1_removal_calls"] += 1

        selected = list(selected)

        for option in selected:
            if option.reward < 0:
                raise ValueError(
                    "Relaxed selection cannot contain negative-reward options."
                )

        while not self.check_feasibility(selected):

            total_compute, total_bandwidth = (
                self.calculate_resource_usage(selected)
            )

            current_violation = self.calculate_violation(
                total_compute,
                total_bandwidth
            )

            best_option = None
            best_score = float("-inf")

            for option in selected:

                violation_after_removal = self.calculate_violation(
                    total_compute - option.compute_allocation,
                    total_bandwidth - option.bandwidth_allocation
                )

                violation_reduction = (
                    current_violation - violation_after_removal
                )

                if violation_reduction <= 0:
                    continue

                if option.reward > 0:

                    removal_score = (
                        violation_reduction / option.reward
                    )

                else:
                    # Paper's zero-reward special case.
                    removal_score = float("inf")

                if removal_score > best_score:

                    best_score = removal_score
                    best_option = option

            if best_option is None:
                raise RuntimeError(
                    "Unable to repair resource violations."
                )

            selected.remove(best_option)

            self.diagnostics["phase1_options_removed"] += 1

        return selected

    # ==========================================
    # PHASE II: REQUEST-BY-REQUEST ADDITION
    # ==========================================

    def add_beneficial_options(self, selected, candidate_options):

        self.diagnostics["phase2_addition_calls"] += 1

        used_compute, used_bandwidth = (
            self.calculate_resource_usage(selected)
        )

        remaining_compute = (
            self.compute_capacity - used_compute
        )

        remaining_bandwidth = (
            self.bandwidth_capacity - used_bandwidth
        )

        # Record residual capacity after Phase I.
        self.diagnostics["remaining_compute_sum"] += remaining_compute
        self.diagnostics["remaining_bandwidth_sum"] += remaining_bandwidth
        self.diagnostics["residual_capacity_samples"] += 1

        selected_request_ids = {
            option.request_id
            for option in selected
        }

        # Group positive-reward alternatives by request.
        options_by_request = {}

        for option in candidate_options:

            if (
                option.request_id not in selected_request_ids
                and option.reward > 0
            ):
                options_by_request.setdefault(
                    option.request_id, []
                ).append(option)

        self.diagnostics["positive_candidates_examined"] += sum(
            len(options)
            for options in options_by_request.values()
        )

        # Diagnostic: count options feasible immediately after Phase I.
        for options in options_by_request.values():

            for option in options:

                if (
                    option.compute_allocation <= remaining_compute
                    and option.bandwidth_allocation <= remaining_bandwidth
                ):
                    self.diagnostics[
                        "initially_feasible_candidates"
                    ] += 1

        # Algorithm 4: process each currently unselected request.
        for request_id, options in options_by_request.items():

            feasible_options = [
                option
                for option in options
                if (
                    option.compute_allocation <= remaining_compute
                    and option.bandwidth_allocation <= remaining_bandwidth
                )
            ]

            if not feasible_options:

                # Record which resource constraints block this request.
                for option in options:

                    compute_fits = (
                        option.compute_allocation <= remaining_compute
                    )

                    bandwidth_fits = (
                        option.bandwidth_allocation <= remaining_bandwidth
                    )

                    if not compute_fits and not bandwidth_fits:

                        self.diagnostics[
                            "blocked_by_both_resources"
                        ] += 1

                    elif not compute_fits:

                        self.diagnostics[
                            "blocked_by_compute"
                        ] += 1

                    elif not bandwidth_fits:

                        self.diagnostics[
                            "blocked_by_bandwidth"
                        ] += 1

                continue

            # Select the highest original-reward feasible option
            # for this request.
            best_option = max(
                feasible_options,
                key=lambda option: option.reward
            )

            selected.append(best_option)

            remaining_compute -= best_option.compute_allocation
            remaining_bandwidth -= best_option.bandwidth_allocation

            selected_request_ids.add(request_id)

            self.diagnostics["phase2_options_added"] += 1

        return selected

    # ==========================================
    # MAIN PFR ALGORITHM
    # ==========================================

    def repair_solution(self, relaxed_selection, candidate_options):

        self.diagnostics["repair_calls"] += 1

        relaxed_selection = list(relaxed_selection)
        candidate_options = list(candidate_options)

        self.validate_options(relaxed_selection)
        self.validate_options(candidate_options)

        selected_request_ids = [
            option.request_id
            for option in relaxed_selection
        ]

        if len(selected_request_ids) != len(set(selected_request_ids)):
            raise ValueError(
                "Relaxed selection contains multiple options "
                "for the same request."
            )

        selected = self.remove_options_until_feasible(
            relaxed_selection
        )

        selected = self.add_beneficial_options(
            selected,
            candidate_options
        )

        if not self.check_feasibility(selected):
            raise RuntimeError(
                "PFR returned an infeasible solution."
            )

        final_request_ids = [
            option.request_id
            for option in selected
        ]

        if len(final_request_ids) != len(set(final_request_ids)):
            raise RuntimeError(
                "PFR selected multiple options for the same request."
            )

        return selected

    # ==========================================
    # GET FEASIBLE SOLUTION
    # ==========================================

    def get_feasible_solution(self, relaxed_selection, candidate_options):

        return self.repair_solution(
            relaxed_selection,
            candidate_options
        )

    # ==========================================
    # GET DIAGNOSTICS
    # ==========================================

    def get_diagnostics(self):

        result = self.diagnostics.copy()

        samples = result["residual_capacity_samples"]

        if samples:

            result["average_remaining_compute"] = (
                result["remaining_compute_sum"] / samples
            )

            result["average_remaining_bandwidth"] = (
                result["remaining_bandwidth_sum"] / samples
            )

        else:

            result["average_remaining_compute"] = 0.0
            result["average_remaining_bandwidth"] = 0.0

        return result
