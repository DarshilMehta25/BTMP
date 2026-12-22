
from Classes.InfraAndDNNModelClass.EdgeServer import EdgeServer
from Classes.CacheManagementClasses.ConfigurationCache import ConfigurationCache
from types import SimpleNamespace


def create_configuration(config_id, storage):
    return SimpleNamespace(
        configuration_id=config_id,
        storage=storage,
        is_cached=False
    )


def test_initial_placement():

    server = EdgeServer(
        server_id=1,
        storage=100,
        computation=1000,
        bandwidth=500,
        compute_cost=0.1,
        bandwidth_cost=0.2
    )

    cache = ConfigurationCache(server)

    c1 = create_configuration(1, 30)
    c2 = create_configuration(2, 40)

    cache.apply_placement([c1, c2])

    assert cache.contains(1)
    assert cache.contains(2)
    assert cache.get_used_storage() == 70
    assert c1.is_cached is True
    assert c2.is_cached is True


def test_placement_replacement():

    server = EdgeServer(
        server_id=1,
        storage=100,
        computation=1000,
        bandwidth=500,
        compute_cost=0.1,
        bandwidth_cost=0.2
    )

    cache = ConfigurationCache(server)

    c1 = create_configuration(1, 30)
    c2 = create_configuration(2, 40)
    c3 = create_configuration(3, 50)

    cache.apply_placement([c1, c2])

    # Replace the old placement with configuration 3.
    cache.apply_placement([c3])

    assert not cache.contains(1)
    assert not cache.contains(2)
    assert cache.contains(3)

    assert c1.is_cached is False
    assert c2.is_cached is False
    assert c3.is_cached is True

    assert cache.get_used_storage() == 50


def test_capacity_validation():

    server = EdgeServer(
        server_id=1,
        storage=100,
        computation=1000,
        bandwidth=500,
        compute_cost=0.1,
        bandwidth_cost=0.2
    )

    cache = ConfigurationCache(server)

    c1 = create_configuration(1, 60)
    c2 = create_configuration(2, 50)

    try:
        cache.apply_placement([c1, c2])
        assert False, "Expected ValueError"

    except ValueError:
        pass

    assert cache.get_used_storage() == 0


if __name__ == "__main__":
    test_initial_placement()
    test_placement_replacement()
    test_capacity_validation()

    print("Cache Placement tests passed!")
