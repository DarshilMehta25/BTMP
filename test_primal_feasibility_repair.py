
from types import SimpleNamespace

from Classes.ProposedOptimizationAlgorithmClasses.PrimalFeasibilityRepair import (
    PrimalFeasibilityRepair
)

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOption import (
    CandidateOption
)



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



def test_primal_feasibility_repair():

    repair = PrimalFeasibilityRepair(
        compute_capacity=100,
        bandwidth_capacity=100
    )

    option1 = create_option(1, 60, 60, 100)
    option2 = create_option(2, 50, 50, 40)
    option3 = create_option(3, 30, 30, 30)

    relaxed_selection = [option1, option2, option3]

    repaired = repair.repair_solution(
        relaxed_selection,
        relaxed_selection
    )

    assert repair.check_feasibility(repaired)

    compute, bandwidth = repair.calculate_resource_usage(repaired)

    assert compute == 90
    assert bandwidth == 90

    assert len(repaired) == 2

    print("PFR tests passed!")
    print("Selected requests:", [o.request_id for o in repaired])
    print("Compute used:", compute)
    print("Bandwidth used:", bandwidth)


if __name__ == "__main__":
    test_primal_feasibility_repair()
