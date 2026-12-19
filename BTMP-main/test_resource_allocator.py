
from Classes.InfraAndDNNModelClass.EdgeServer import EdgeServer
from Classes.RequestAndCommunicationClasses.ServiceRequest import ServiceRequest
from Classes.ResourceAllocationClasses.ResourceAllocator import ResourceAllocator


def test_resource_allocator():

    server = EdgeServer(
        server_id=1,
        storage=1000,
        computation=100,
        bandwidth=200,
        compute_cost=0.5,
        bandwidth_cost=0.2
    )

    allocator = ResourceAllocator(server)

    request = ServiceRequest(
        request_id=1,
        service_class_id=1,
        minimum_accuracy=0.85,
        deadline=10,
        spectral_efficiency=2,
        local_inference_time=1,
        local_cost=100,
        device_costs={1: 20},
        arrival_slot=0
    )

    # Initial resources
    assert server.available_computation == 100
    assert server.available_bandwidth == 200

    # Feasibility check
    assert allocator.check_feasibility(30, 50)

    # Allocate resources
    assert allocator.allocate_resources(request, 30, 50)

    assert server.available_computation == 70
    assert server.available_bandwidth == 150

    # Check allocation
    allocation = allocator.get_allocation(request)

    assert allocation["computation"] == 30
    assert allocation["bandwidth"] == 50

    # Insufficient resources
    assert not allocator.allocate_resources(
        ServiceRequest(
            request_id=2,
            service_class_id=1,
            minimum_accuracy=0.85,
            deadline=10,
            spectral_efficiency=2,
            local_inference_time=1,
            local_cost=100,
            device_costs={1: 20},
            arrival_slot=0
        ),
        100,
        100
    )

    # Release resources
    assert allocator.release_resources(request)

    assert server.available_computation == 100
    assert server.available_bandwidth == 200

    print("ResourceAllocator tests passed!")


if __name__ == "__main__":
    test_resource_allocator()
