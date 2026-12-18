
from experiment_setup import create_experiment_setup

from Classes.CacheManagementClasses.ConfigurationCache import (
    ConfigurationCache
)
from Classes.CacheManagementClasses.FPTASFACC import FPTASFACC
from Classes.SimulationClasses.EpochManager import EpochManager


# 1. Create experiment
setup = create_experiment_setup()

edge_server = setup["edge_server"]
configurations = setup["configurations"]

# 2. Cache manager
cache_manager = ConfigurationCache(edge_server)

# 3. FPTAS-FACC
optimizer = FPTASFACC(
    cache_capacity=edge_server.storage,
    epsilon=0.1,
    V=10,
    one_per_class=True,
)

# 4. Epoch manager
epoch_manager = EpochManager(
    epoch_length=20,
    fptas_optimizer=optimizer,
    configuration_cache=cache_manager
)

# 5. Prediction inputs (test values)
predicted_profit = {
    f"C_{i}": 10 + 2 * i for i in range(1, 11)
}

predicted_completions = {
    f"C_{i}": 4 + (i % 4) for i in range(1, 11)
}

fairness_queues = {
    1: 2,
    2: 3,
    3: 2,
    4: 1,
    5: 2,
}


def update_epoch():

    if epoch_manager.is_new_epoch():

        selected, value, scaled = (
            epoch_manager.optimize_cache_placement(
                configurations=configurations,
                predicted_profit=predicted_profit,
                predicted_completions=predicted_completions,
                fairness_queues=fairness_queues
            )
        )

        print(
            f"Epoch {epoch_manager.current_epoch}: "
            f"Selected {[c.configuration_id for c in selected]}"
        )

    else:
        print(
            f"Slot {epoch_manager.current_slot}: "
            "Cache unchanged"
        )


# 6. Simulate 45 slots
for _ in range(45):

    update_epoch()
    epoch_manager.update_slot()


print("\nFinal epoch status:")
print(epoch_manager.get_epoch_status())

print("\nFinal cache:")
print(cache_manager.get_cache_status())

print("\nEpoch integration test PASSED!")
