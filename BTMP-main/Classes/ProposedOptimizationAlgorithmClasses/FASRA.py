
class FASRA:
    """
    Fairness-Aware Service Request Admission (FASRA).

    Coordinates:
    1. Candidate option generation.
    2. LR-PDH optimization.
    3. Final selected-option validation.

    Resource allocation, inference execution and fairness queue
    updates remain the responsibility of SimulationController.
    """

    def __init__(self, candidate_option_generator, lr_pdh):

        if candidate_option_generator is None:
            raise ValueError(
                "CandidateOptionGenerator cannot be None."
            )

        if lr_pdh is None:
            raise ValueError(
                "LRPDH optimizer cannot be None."
            )

        self.candidate_option_generator = candidate_option_generator
        self.lr_pdh = lr_pdh

        self.candidate_options = []
        self.selected_options = []
        self.selected_requests = []

        self.lower_bound = 0.0
        self.upper_bound = 0.0

    # ==========================================
    # GENERATE CANDIDATE OPTIONS
    # ==========================================

    def generate_candidates(self, requests):

        requests = list(requests)

        self.candidate_options = (
            self.candidate_option_generator.generate_options(
                requests
            )
        )

        return self.candidate_options

    # ==========================================
    # SELECT REQUESTS USING LR-PDH
    # ==========================================

    def select_requests(self, requests):

        self.selected_options = []
        self.selected_requests = []

        self.lower_bound = 0.0
        self.upper_bound = 0.0

        # Step 1: Generate all feasible candidate options.
        self.generate_candidates(requests)

        # Step 2: Optimize the candidate options.
        (
            self.selected_options,
            self.lower_bound,
            self.upper_bound
        ) = self.lr_pdh.optimize(
            self.candidate_options
        )

        # Step 3: Extract selected requests.
        self.selected_requests = [
            option.request
            for option in self.selected_options
        ]

        return (
            self.selected_options,
            self.lower_bound,
            self.upper_bound
        )

    # ==========================================
    # COMPLETE FASRA OPTIMIZATION
    # ==========================================

    def optimize(self, requests):

        return self.select_requests(requests)

    # ==========================================
    # GET RESULTS
    # ==========================================

    def get_selected_options(self):

        return list(self.selected_options)

    def get_selected_requests(self):

        return list(self.selected_requests)

    def get_candidate_options(self):

        return list(self.candidate_options)

    def get_optimization_bounds(self):

        return {
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound
        }


class GreedyFASRA:
    """Drop-in FASRA-compatible adapter for greedy selection baselines.

    ``fairness_aware=False`` implements profit-only selection (POS): the
    candidate generator is asked to omit virtual-queue rewards. ``True``
    implements greedy resource allocation (GRA) with the normal FASRA reward.
    """

    def __init__(self, candidate_option_generator, greedy_allocator):
        if candidate_option_generator is None or greedy_allocator is None:
            raise ValueError("Candidate generator and greedy allocator are required")
        self.candidate_option_generator = candidate_option_generator
        self.greedy_allocator = greedy_allocator
        self.candidate_options = []
        self.selected_options = []
        self.lower_bound = 0.0
        self.upper_bound = 0.0

    def optimize(self, requests):
        self.candidate_options = self.candidate_option_generator.generate_options(requests)
        self.selected_options = self.greedy_allocator.allocate(self.candidate_options)
        objective = sum(float(option.reward) for option in self.selected_options)
        # For a feasible greedy solution, this is a primal objective only;
        # no dual upper bound is claimed for this baseline.
        self.lower_bound = objective
        self.upper_bound = None
        return list(self.selected_options), self.lower_bound, self.upper_bound

    def get_candidate_options(self):
        return list(self.candidate_options)

    def get_selected_options(self):
        return list(self.selected_options)
