
import pytest

from Classes.InfraAndDNNModelClass.EndDevice import EndDevice
from Classes.InfraAndDNNModelClass.ServiceClass import ServiceClass
from Classes.RequestAndCommunicationClasses.RequestGenerator import (
    RequestGenerator
)


def test_request_generator():

    service_class = ServiceClass(
        service_class_id=1,
        service_name="Image Classification",
        minimum_accuracy=0.80,
        minimum_completion_ratio=0.90,
        priority=1
    )

    devices = [
        EndDevice(1, 100, 0.05, 2, 1),
        EndDevice(2, 150, 0.04, 3, 1),
        EndDevice(3, 200, 0.03, 4, 1)
    ]

    # Illustrative local inference costs.
    local_costs = {
        1: 5.0,
        2: 6.0,
        3: 7.0
    }

    generator = RequestGenerator(
        service_classes=[service_class],
        devices=devices,
        arrival_rates={1: 5},
        accuracy_ranges={1: (0.80, 0.95)},
        deadline_ranges={1: (0.05, 0.20)},
        spectral_efficiency_range=(1.0, 5.0),
        local_costs=local_costs,
        random_seed=42
    )

    requests = generator.generate_requests(0)

    for request in requests:
        print(request.get_request_details())

    assert all(r.service_class_id == 1 for r in requests)

    assert all(
        0.80 <= r.minimum_accuracy <= 0.95
        for r in requests
    )

    assert all(
        0.05 <= r.deadline <= 0.20
        for r in requests
    )

    assert all(
        r.spectral_efficiency > 0
        for r in requests
    )

    assert all(
        r.local_cost == local_costs[
            next(
                d.device_id for d in devices
                if d.service_class_id == r.service_class_id
            )
        ]
        or r.local_cost in local_costs.values()
        for r in requests
    )

    assert sum(d.total_requests for d in devices) == len(requests)

    print("\nRequestGenerator tests passed!")
