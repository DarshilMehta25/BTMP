
from Classes.InfraAndDNNModelClass.EdgeServer import EdgeServer


def test_edge_server():

    server = EdgeServer(
        server_id=1,
        storage=1000,
        computation=100,
        bandwidth=50,
        compute_cost=0.5,
        bandwidth_cost=0.2
    )

    assert server.allocate_computation(30) is True
    assert server.available_computation == 70

    assert server.allocate_bandwidth(20) is True
    assert server.available_bandwidth == 30

    assert server.allocate_computation(200) is False

    server.reset_resources()

    assert server.available_computation == 100
    assert server.available_bandwidth == 50

    print("EDGE SERVER TEST PASSED")


if __name__ == "__main__":
    test_edge_server()
