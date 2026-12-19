
from Classes.InfraAndDNNModelClass.EdgeServer import EdgeServer
from Classes.InfraAndDNNModelClass.Configuration import Configuration
from Classes.RequestAndCommunicationClasses.ServiceRequest import ServiceRequest
from Classes.FairnessClasses.FairnessManager import FairnessManager
from Classes.ProposedOptimizationAlgorithmClasses.CandidateOptionGenerator import CandidateOptionGenerator


def test_candidate_option_generator():

    server = EdgeServer(
        server_id=1,
        storage=1000,
        computation=100,
        bandwidth=200,
        compute_cost=0.5,
        bandwidth_cost=0.2
    )

    service_class = type(
        "TestServiceClass",
        (),
        {
            "service_class_id": 1,
            "minimum_completion_ratio": 0.8
        }
    )()

    fairness_manager = FairnessManager([service_class])

    configuration = Configuration(
        configuration_id=1,
        model_id=1,
        service_class_id=1,
        storage=100,
        accuracy=0.90,
        computation=20,
        feature_map_size=40
    )

    server.cached_configurations[configuration.configuration_id] = configuration
    configuration.mark_as_cached()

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

    generator = CandidateOptionGenerator(
        edge_server=server,
        fairness_manager=fairness_manager,
        control_parameter=2,
        allocation_levels=[
            (5, 4),
            (10, 8),
            (2, 2)
        ],
        overhead=1
    )

    options = generator.generate_options([request])

    # (5, 4) gives latency 11 and is feasible.
    # (10, 8) gives latency 8.5 and is feasible.
    # (2, 2) gives latency 22 and violates the deadline.

    assert len(options) == 2

    assert all(
        option.request_id == request.request_id
        for option in options
    )

    assert all(
        option.configuration_id == configuration.configuration_id
        for option in options
    )

    assert all(
        option.reward > 0
        for option in options
    )

    print("CandidateOptionGenerator tests passed!")


if __name__ == "__main__":
    test_candidate_option_generator()
