
from Classes.InfraAndDNNModelClass.Configuration import Configuration
from Classes.RequestAndCommunicationClasses.ServiceRequest import ServiceRequest
from Classes.RequestAndCommunicationClasses.LatencyCalculator import LatencyCalculator


def test_latency_calculator():

    request = ServiceRequest(
        request_id=1,
        service_class_id="SC1",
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
        service_class_id="SC1",
        storage=100,
        accuracy=0.90,
        computation=20,
        feature_map_size=40
    )

    latency = LatencyCalculator.calculate_latency(
        request,
        configuration,
        compute_allocation=5,
        bandwidth_allocation=4,
        overhead=1
    )

    # 1 + (20/5) + (40/(2*4)) + 1 = 9
    assert abs(latency - 11.0) < 1e-9

    assert LatencyCalculator.meets_deadline(
        request,
        configuration,
        5,
        4,
        1
    ) is True

    assert LatencyCalculator.meets_deadline(
        request,
        configuration,
        2,
        2,
        1
    ) is False

    print("LATENCY CALCULATOR TEST PASSED")


if __name__ == "__main__":
    test_latency_calculator()
