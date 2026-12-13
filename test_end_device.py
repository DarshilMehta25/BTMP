
from Classes.InfraAndDNNModelClass.EndDevice import EndDevice


def test_end_device():

    device = EndDevice(
        device_id="D1",
        local_computation=2.5,
        local_inference_time=0.02,
        communication_power=0.5,
        service_class_id="SC1"
    )

    device.record_request()
    device.record_request()
    device.record_successful_request()

    assert device.total_requests == 2
    assert device.successful_requests == 1
    assert device.get_success_rate() == 0.5

    print("END DEVICE TEST PASSED")


if __name__ == "__main__":
    test_end_device()
