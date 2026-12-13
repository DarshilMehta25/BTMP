
from types import SimpleNamespace

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOption import (
    CandidateOption
)
from Classes.ProposedOptimizationAlgorithmClasses.LRPDH import LRPDH


def create_option(request_id, compute, bandwidth, reward):

    request = SimpleNamespace(
        request_id=request_id,
        service_class_id=1
    )

    configuration = SimpleNamespace(
        configuration_id=1
    )

    return CandidateOption(
        request=request,
        configuration=configuration,
        compute_allocation=compute,
        bandwidth_allocation=bandwidth,
        reward=reward
    )


def test_lr_pdh():

    # Create candidate options.
    options = [
        create_option(1, 30, 20, 100),
        create_option(1, 40, 30, 120),
        create_option(2, 40, 30, 90),
        create_option(3, 20, 20, 60)
    ]

    # Initialize LR-PDH.
    optimizer = LRPDH(
        compute_capacity=100,
        bandwidth_capacity=100,
        step_sizes=[0.01, 0.01, 0.01, 0.01]
    )

    best_solution, lower_bound, upper_bound = optimizer.optimize(
        options
    )

    # Check one option per request.
    request_ids = [
        option.request_id for option in best_solution
    ]

    assert len(request_ids) == len(set(request_ids))

    # Check resource feasibility.
    compute_used = sum(
        option.compute_allocation for option in best_solution
    )

    bandwidth_used = sum(
        option.bandwidth_allocation for option in best_solution
    )

    assert compute_used <= 100
    assert bandwidth_used <= 100

    # Check bounds.
    assert lower_bound <= upper_bound

    print("LR-PDH tests passed!")
    print("Selected requests:", request_ids)
    print("Compute used:", compute_used)
    print("Bandwidth used:", bandwidth_used)
    print("Lower bound:", lower_bound)
    print("Upper bound:", upper_bound)


if __name__ == "__main__":
    test_lr_pdh()
