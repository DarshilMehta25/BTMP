
from Classes.InfraAndDNNModelClass.DNNModel import DNNModel
from Classes.InfraAndDNNModelClass.Configuration import Configuration


def test_dnn_model():

    model = DNNModel(
        model_id="M1",
        model_name="ResNet50",
        service_class_id="SC1"
    )

    config1 = Configuration(
        configuration_id="C1",
        model_id="M1",
        service_class_id="SC1",
        storage=89.75,
        accuracy=0.9197,
        computation=22,
        feature_map_size=7,
        quantization=1.0,
    )

    config2 = Configuration(
        configuration_id="C2",
        model_id="M1",
        service_class_id="SC1",
        storage=22.44,
        accuracy=0.9186,
        computation=14.6,
        feature_map_size=4.6,
        quantization=0.25,
    )

    assert model.add_configuration(config1)
    assert model.add_configuration(config2)

    assert len(model.get_all_configurations()) == 2

    assert model.get_configuration("C1") is config1
    assert model.get_configurations_by_quantization(0.25) == [config2]

    feasible = model.get_accuracy_feasible_configurations(0.919)

    assert len(feasible) == 1
    assert feasible[0].configuration_id == "C1"

    assert model.remove_configuration("C2")
    assert len(model.get_all_configurations()) == 1

    print("DNN MODEL TEST PASSED")


if __name__ == "__main__":
    test_dnn_model()
