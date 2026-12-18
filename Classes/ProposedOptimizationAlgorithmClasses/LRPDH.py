from math import isfinite

from Classes.ProposedOptimizationAlgorithmClasses.PrimalFeasibilityRepair import (
    PrimalFeasibilityRepair
)


class LRPDH:
    """Lagrangian Relaxation with Primal-Dual Heuristic.

    The optimizer records the best dual upper bound and best feasible
    primal lower bound after every multiplier-update iteration. The
    percentage gap follows the paper's definition:

        Gap(r) = (UB(r) - LB(r)) / UB(r) * 100

    Here UB(r) is the best (smallest) upper bound observed up to iteration r,
    and LB(r) is the best feasible objective observed up to iteration r.
    """

    def __init__(
        self,
        compute_capacity,
        bandwidth_capacity,
        step_sizes,
        initial_lambda_compute=0.0,
        initial_lambda_bandwidth=0.0,
        max_iterations=None,
        gap_tolerance=0.0
    ):
        if (
            not isfinite(compute_capacity)
            or not isfinite(bandwidth_capacity)
            or compute_capacity <= 0
            or bandwidth_capacity <= 0
        ):
            raise ValueError(
                "Resource capacities must be positive and finite."
            )

        if not step_sizes:
            raise ValueError("At least one step size is required.")

        if any(not isfinite(step) or step <= 0 for step in step_sizes):
            raise ValueError(
                "All step sizes must be positive and finite."
            )

        if (
            not isfinite(initial_lambda_compute)
            or not isfinite(initial_lambda_bandwidth)
            or initial_lambda_compute < 0
            or initial_lambda_bandwidth < 0
        ):
            raise ValueError(
                "Initial multipliers must be nonnegative and finite."
            )

        if max_iterations is not None:
            if not isinstance(max_iterations, int) or max_iterations <= 0:
                raise ValueError("max_iterations must be a positive integer.")

        if not isfinite(gap_tolerance) or gap_tolerance < 0:
            raise ValueError("gap_tolerance must be nonnegative and finite.")

        self.compute_capacity = compute_capacity
        self.bandwidth_capacity = bandwidth_capacity
        self.step_sizes = list(step_sizes)
        self.max_iterations = (
            len(self.step_sizes) if max_iterations is None else max_iterations
        )
        self.gap_tolerance = float(gap_tolerance)

        self.initial_lambda_compute = initial_lambda_compute
        self.initial_lambda_bandwidth = initial_lambda_bandwidth
        self.lambda_compute = initial_lambda_compute
        self.lambda_bandwidth = initial_lambda_bandwidth

        self.pfr = PrimalFeasibilityRepair(
            compute_capacity,
            bandwidth_capacity
        )

        self.convergence_history = []

        self.diagnostics = {
            "optimization_calls": 0,
            "inner_iterations": 0,
            "max_iterations": self.max_iterations,
            "last_iterations_executed": 0,
            "infeasible_relaxed_selections": 0,
            "pfr_invocations": 0,
            "duality_gap_sum": 0.0,
            "duality_gap_count": 0,
            "average_duality_gap": 0.0,
            "percentage_gap_sum": 0.0,
            "percentage_gap_count": 0,
            "average_percentage_gap": 0.0
        }

    # ==========================================
    # VALIDATE CANDIDATE OPTIONS
    # ==========================================

    @staticmethod
    def validate_candidate_options(candidate_options):
        for option in candidate_options:
            if not isfinite(option.reward):
                raise ValueError(
                    "Candidate option reward must be finite."
                )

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
                    "Every candidate option must have a request ID."
                )

    # ==========================================
    # ADJUSTED REWARD
    # ==========================================

    def calculate_adjusted_reward(self, option):
        return (
            option.reward
            - self.lambda_compute * option.compute_allocation
            - self.lambda_bandwidth * option.bandwidth_allocation
        )

    # ==========================================
    # SOLVE LAGRANGIAN-RELAXED PROBLEM
    # ==========================================

    def select_relaxed_options(self, candidate_options):
        options_by_request = {}

        for option in candidate_options:
            options_by_request.setdefault(
                option.request_id, []
            ).append(option)

        selected = []
        total_adjusted_reward = 0.0

        for options in options_by_request.values():
            best_option = None
            best_adjusted_reward = 0.0

            for option in options:
                adjusted_reward = self.calculate_adjusted_reward(option)

                if adjusted_reward > best_adjusted_reward:
                    best_option = option
                    best_adjusted_reward = adjusted_reward

            if best_option is not None:
                selected.append(best_option)
                total_adjusted_reward += best_adjusted_reward

        return selected, total_adjusted_reward

    # ==========================================
    # LAGRANGIAN DUAL UPPER BOUND
    # ==========================================

    def calculate_upper_bound(self, total_adjusted_reward):
        return (
            self.lambda_compute * self.compute_capacity
            + self.lambda_bandwidth * self.bandwidth_capacity
            + total_adjusted_reward
        )

    # ==========================================
    # UPDATE LAGRANGIAN MULTIPLIERS
    # ==========================================

    def update_multipliers(self, relaxed_selection, step_size):
        compute_used, bandwidth_used = (
            self.pfr.calculate_resource_usage(relaxed_selection)
        )

        self.lambda_compute = max(
            0.0,
            self.lambda_compute
            + step_size * (compute_used - self.compute_capacity)
        )

        self.lambda_bandwidth = max(
            0.0,
            self.lambda_bandwidth
            + step_size * (bandwidth_used - self.bandwidth_capacity)
        )

    # ==========================================
    # GAP CALCULATION
    # ==========================================

    @staticmethod
    def calculate_percentage_gap(upper_bound, lower_bound):
        """Return the nonnegative percentage primal-dual gap.

        A zero upper bound with a zero lower bound has a zero gap. A zero
        upper bound with a positive lower bound is mathematically inconsistent
        with valid primal/dual bounds, so it is reported as None rather than
        dividing by zero or fabricating a percentage.
        """
        if upper_bound < 0 or lower_bound < 0:
            raise ValueError("Primal and dual bounds must be nonnegative.")

        if upper_bound == 0:
            return 0.0 if lower_bound == 0 else None

        return max(0.0, (upper_bound - lower_bound) / upper_bound * 100.0)

    # ==========================================
    # MAIN LR-PDH OPTIMIZATION
    # ==========================================

    def optimize(self, candidate_options):
        candidate_options = list(candidate_options)
        self.diagnostics["optimization_calls"] += 1
        call_index = self.diagnostics["optimization_calls"]

        self.lambda_compute = self.initial_lambda_compute
        self.lambda_bandwidth = self.initial_lambda_bandwidth

        if not candidate_options:
            return [], 0.0, 0.0

        self.validate_candidate_options(candidate_options)

        lower_bound = 0.0
        upper_bound = float("inf")
        best_solution = []
        call_history = []

        active_step_sizes = list(self.step_sizes[:self.max_iterations])
        while len(active_step_sizes) < self.max_iterations:
            active_step_sizes.append(active_step_sizes[-1])

        iterations_executed = 0
        for iteration, step_size in enumerate(active_step_sizes, start=1):
            self.diagnostics["inner_iterations"] += 1
            iterations_executed = iteration

            # Preserve the multipliers used to solve this iteration.
            lambda_compute_used = self.lambda_compute
            lambda_bandwidth_used = self.lambda_bandwidth

            # Step 1: Solve the Lagrangian-relaxed problem.
            relaxed_selection, total_adjusted_reward = (
                self.select_relaxed_options(candidate_options)
            )

            # Step 2: Calculate the dual upper bound.
            current_upper_bound = self.calculate_upper_bound(
                total_adjusted_reward
            )
            upper_bound = min(upper_bound, current_upper_bound)

            # Step 3: Repair an infeasible relaxed selection if necessary.
            if self.pfr.check_feasibility(relaxed_selection):
                feasible_solution = list(relaxed_selection)
            else:
                self.diagnostics[
                    "infeasible_relaxed_selections"
                ] += 1
                self.diagnostics["pfr_invocations"] += 1
                feasible_solution = self.pfr.repair_solution(
                    relaxed_selection,
                    candidate_options
                )

            # Step 4: Update the best feasible primal lower bound.
            current_objective = sum(
                option.reward for option in feasible_solution
            )

            if current_objective > lower_bound:
                lower_bound = current_objective
                best_solution = list(feasible_solution)

            # Record the bounds before the multiplier update. These are the
            # bounds associated with the current relaxed subproblem.
            percentage_gap = self.calculate_percentage_gap(
                upper_bound,
                lower_bound
            )

            iteration_record = {
                "optimization_call": call_index,
                "iteration": iteration,
                "step_size": step_size,
                "lambda_compute": lambda_compute_used,
                "lambda_bandwidth": lambda_bandwidth_used,
                "current_upper_bound": current_upper_bound,
                "best_upper_bound": upper_bound,
                "current_lower_bound": current_objective,
                "best_lower_bound": lower_bound,
                "percentage_gap": percentage_gap
            }
            call_history.append(iteration_record)
            self.convergence_history.append(iteration_record.copy())

            # Step 5: Update multipliers using relaxed resource consumption.
            self.update_multipliers(relaxed_selection, step_size)

            if (
                self.gap_tolerance > 0.0
                and percentage_gap is not None
                and percentage_gap <= self.gap_tolerance
            ):
                break

        self.diagnostics["last_iterations_executed"] = iterations_executed

        # ==========================================
        # RECORD FINAL DUALITY GAP FOR THIS CALL
        # ==========================================

        if isfinite(upper_bound):
            absolute_gap = max(0.0, upper_bound - lower_bound)
            self.diagnostics["duality_gap_sum"] += absolute_gap
            self.diagnostics["duality_gap_count"] += 1
            self.diagnostics["average_duality_gap"] = (
                self.diagnostics["duality_gap_sum"]
                / self.diagnostics["duality_gap_count"]
            )

        valid_percentage_gaps = [
            record["percentage_gap"]
            for record in call_history
            if record["percentage_gap"] is not None
        ]

        if valid_percentage_gaps:
            self.diagnostics["percentage_gap_sum"] += sum(
                valid_percentage_gaps
            )
            self.diagnostics["percentage_gap_count"] += len(
                valid_percentage_gaps
            )
            self.diagnostics["average_percentage_gap"] = (
                self.diagnostics["percentage_gap_sum"]
                / self.diagnostics["percentage_gap_count"]
            )

        # ==========================================
        # FINAL SOLUTION VALIDATION
        # ==========================================

        if not self.pfr.check_feasibility(best_solution):
            raise RuntimeError(
                "LR-PDH returned an infeasible solution."
            )

        selected_request_ids = [
            option.request_id for option in best_solution
        ]

        if len(selected_request_ids) != len(set(selected_request_ids)):
            raise RuntimeError(
                "Multiple options selected for the same request."
            )

        return best_solution, lower_bound, upper_bound

    # ==========================================
    # HISTORY AND DIAGNOSTICS
    # ==========================================

    def get_convergence_history(self):
        """Return a copy of all per-iteration convergence records."""
        return [record.copy() for record in self.convergence_history]

    def get_diagnostics(self):
        return self.diagnostics.copy()
