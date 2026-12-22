
from Classes.InfraAndDNNModelClass.EdgeServer import EdgeServer
from Classes.InfraAndDNNModelClass.Configuration import Configuration
from Classes.CacheManagementClasses.ConfigurationCache import ConfigurationCache


def test_configuration_cache():

    server = EdgeServer(1, 500, 100, 50, 0.5, 0.2)
    cache = ConfigurationCache(server)

    c1 = Configuration("C1", "M1", "SC1", 100, 0.95, 20, 5)
    c2 = Configuration("C2", "M1", "SC1", 150, 0.90, 25, 6)
    c3 = Configuration("C3", "M1", "SC1", 200, 0.85, 30, 7)

    assert cache.add_configuration(c1)
    assert cache.add_configuration(c2)

    assert cache.get_used_storage() == 250
    assert cache.get_available_storage() == 250

    cache.apply_placement([c2, c3])

    assert cache.contains("C2")
    assert cache.contains("C3")
    assert not cache.contains("C1")

    assert cache.get_used_storage() == 350

    status = cache.get_cache_status()
    assert status["number_of_configurations"] == 2

    print("CONFIGURATION CACHE TEST PASSED")


if __name__ == "__main__":
    test_configuration_cache()
