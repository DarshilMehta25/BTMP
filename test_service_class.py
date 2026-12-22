
from Classes.InfraAndDNNModelClass.ServiceClass import ServiceClass


def test_service_class():

    service = ServiceClass(
        service_class_id="SC1",
        service_name="Image Classification",
        minimum_accuracy=0.85,
        minimum_completion_ratio=0.80,
        priority=1,
        model_id="M_4",
        model_name="ResNet50",
    )
    assert service.model_id == "M_4"
    assert service.model_name == "ResNet50"

    service.record_request()
    service.record_request()
    service.record_request()

    service.record_completion()
    service.record_completion()

    assert service.total_requests == 3
    assert service.completed_requests == 2
    assert abs(service.get_completion_ratio() - (2 / 3)) < 1e-9
    assert service.get_remaining_requests() == 1

    print("SERVICE CLASS TEST PASSED")


if __name__ == "__main__":
    test_service_class()
