
from Classes.RequestAndCommunicationClasses.ServiceRequest import ServiceRequest
from Classes.InfraAndDNNModelClass.Configuration import Configuration


def test_service_request():

    request = ServiceRequest(
        request_id="R1",
        service_class_id="SC1",
        minimum_accuracy=0.90,
        deadline=0.5,
        spectral_efficiency=2.0,
        local_inference_time=0.02,
        local_cost=100,
        device_costs={"C1": 30},
        arrival_slot=1
    )

    config = Configuration(
        configuration_id="C1",
        model_id="M1",
        service_class_id="SC1",
        storage=100,
        accuracy=0.95,
        computation=20,
        feature_map_size=5
    )

    assert request.is_configuration_eligible(config)
    assert request.get_reservation_price("C1") == 70

    request.mark_as_accepted("C1")
    request.mark_as_completed()

    assert request.is_accepted
    assert request.is_completed
    assert request.selected_configuration_id == "C1"

    print("SERVICE REQUEST TEST PASSED")


if __name__ == "__main__":
    test_service_request()
