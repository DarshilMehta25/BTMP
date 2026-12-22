from Classes.InfraAndDNNModelClass.Configuration import Configuration


def test_configuration():

    config = Configuration(
        configuration_id="C1",
        model_id="M1",
        service_class_id="SC1",
        storage=128.09,
        accuracy=0.8632,
        computation=20,
        feature_map_size=5,
        quantization=0.25,
    )

    assert config.storage == 128.09
    assert config.accuracy == 0.8632
    assert config.quantization == 0.25
    assert config.computation == 20
    assert config.feature_map_size == 5

    assert config.satisfies_accuracy(0.85)
    assert not config.satisfies_accuracy(0.95)

    config.mark_as_cached()
    assert config.is_cached is True

    config.mark_as_not_cached()
    assert config.is_cached is False

    print("CONFIGURATION TEST PASSED")


if __name__ == "__main__":
    test_configuration()