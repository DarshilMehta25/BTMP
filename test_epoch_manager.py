
from Classes.SimulationClasses.EpochManager import EpochManager


class MockOptimizer:

    def optimize(self, configurations, predicted_profit,
                 predicted_completions, fairness_queues):

        return [configurations[0]], 400.0, 40


class MockCache:

    def __init__(self):
        self.selected = []

    def apply_placement(self, selected):
        self.selected = list(selected)
        return True


def test_epoch_manager():

    configurations = [
        type("Config", (), {
            "configuration_id": 1
        })(),
        type("Config", (), {
            "configuration_id": 2
        })()
    ]

    optimizer = MockOptimizer()
    cache = MockCache()

    manager = EpochManager(
        epoch_length=20,
        fptas_optimizer=optimizer,
        configuration_cache=cache
    )

    # Slot 0: first epoch placement
    assert manager.is_new_epoch()

    selected, value, scaled = manager.optimize_cache_placement(
        configurations,
        {1: 100, 2: 200},
        {1: 10, 2: 20},
        {1: 5}
    )

    assert len(selected) == 1
    assert value == 400.0
    assert scaled == 40
    assert len(cache.selected) == 1

    # Advance through 20 slots
    for _ in range(20):
        manager.update_slot()

    assert manager.current_slot == 20
    assert manager.current_epoch == 1
    assert manager.is_new_epoch()

    # Optimization must not run in the middle of an epoch
    manager.update_slot()

    try:
        manager.optimize_cache_placement(
            configurations,
            {1: 100},
            {1: 10},
            {1: 5}
        )
        assert False, "Expected RuntimeError"

    except RuntimeError:
        pass


if __name__ == "__main__":
    test_epoch_manager()
    print("Epoch Manager tests passed!")
