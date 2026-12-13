
from Classes.RequestAndCommunicationClasses.ServiceRequest import ServiceRequest
from Classes.InfraAndDNNModelClass.Configuration import Configuration
from Classes.ProposedOptimizationAlgorithmClasses.CandidateOption import CandidateOption


def test_candidate_option():

    request = ServiceRequest(
        request_id=1,
        service_class_id=1,
        minimum_accuracy=0.85,
        deadline=12,
        spectral_efficiency=2,
        local_inference_time=1,
        local_cost=100,
        device_costs={1: 20},
        arrival_slot=0
    )

    configuration = Configuration(
        configuration_id=1,
        model_id=1,
        service_class_id=1,
        storage=100,
        accuracy=0.90,
        computation=20,
        feature_map_size=40
    )

    option = CandidateOption(
        request=request,
        configuration=configuration,
        compute_allocation=5,
        bandwidth_allocation=4,
        reward=35.0
    )

    assert option.request_id == 1
    assert option.configuration_id == 1
    assert option.service_class_id == 1

    assert option.get_resource_usage() == {
        "computation": 5,
        "bandwidth": 4
    }

    assert option.is_selected is False

    option.select()
    assert option.is_selected is True

    option.deselect()
    assert option.is_selected is False

    details = option.get_details()
    assert details["reward"] == 35.0

    print("CandidateOption tests passed!")


if __name__ == "__main__":
    test_candidate_option()
