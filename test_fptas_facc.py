
from types import SimpleNamespace

from Classes.CacheManagementClasses.FPTASFACC import FPTASFACC


def test_fptas_facc():

    configurations = [
        SimpleNamespace(
            configuration_id=1,
            service_class_id=1,
            storage=40
        ),
        SimpleNamespace(
            configuration_id=2,
            service_class_id=1,
            storage=50
        ),
        SimpleNamespace(
            configuration_id=3,
            service_class_id=2,
            storage=30
        ),
        SimpleNamespace(
            configuration_id=4,
            service_class_id=2,
            storage=80
        )
    ]

    predicted_profit = {
        1: 100,
        2: 150,
        3: 80,
        4: 200
    }

    predicted_completions = {
        1: 10,
        2: 15,
        3: 8,
        4: 20
    }

    fairness_queues = {
        1: 5,
        2: 10
    }

    optimizer = FPTASFACC(
        cache_capacity=100,
        epsilon=0.1,
        V=1
    )

    selected, selected_value, scaled_value = optimizer.optimize(
        configurations,
        predicted_profit,
        predicted_completions,
        fairness_queues
    )

    selected_storage = sum(
        config.storage for config in selected
    )

    assert selected_storage <= 100

    selected_ids = [
        config.configuration_id for config in selected
    ]

    assert len(selected_ids) == len(set(selected_ids))

    assert selected_value > 0

    print("FPTAS-FACC tests passed!")
    print("Selected configurations:", selected_ids)
    print("Storage used:", selected_storage)
    print("Selected value:", selected_value)
    print("Scaled value:", scaled_value)


if __name__ == "__main__":
    test_fptas_facc()
