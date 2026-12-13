
from experiment_setup import create_experiment_setup

from Classes.CacheManagementClasses.ConfigurationCache import (
    ConfigurationCache
)

from Classes.CacheManagementClasses.FPTASFACC import FPTASFACC


# Create experiment objects
setup = create_experiment_setup()

edge_server = setup["edge_server"]
configurations = setup["configurations"]
service_classes = setup["service_classes"]

# Create cache manager
cache_manager = ConfigurationCache(edge_server)

# Create FPTAS-FACC
optimizer = FPTASFACC(
    cache_capacity=100,
    epsilon=0.1,
    V=10
)

# Test inputs (experimental values, not paper parameters)
predicted_profit = {
    "C_1": 10,
    "C_2": 20,
    "C_3": 15,
    "C_4": 25
}

predicted_completions = {
    "C_1": 5,
    "C_2": 8,
    "C_3": 6,
    "C_4": 9
}

fairness_queues = {
    1: 2,
    2: 3
}

# Run cache optimization
selected, selected_value, scaled_value = optimizer.optimize(
    configurations=configurations,
    predicted_profit=predicted_profit,
    predicted_completions=predicted_completions,
    fairness_queues=fairness_queues
)

# Apply selected placement to actual edge server
cache_manager.apply_placement(selected)

# Display results
print("\n========== FPTAS-FACC RESULTS ==========")

print("Selected configurations:")

for config in selected:
    print(
        config.configuration_id,
        "| Storage:", config.storage,
        "| Accuracy:", config.accuracy
    )

print("\nSelected value:", selected_value)
print("Scaled value:", scaled_value)

print("\nCache status:")
print(cache_manager.get_cache_status())

print("\nEdge server status:")
edge_server.display_server_details()

# Assertions
assert cache_manager.get_used_storage() <= cache_manager.capacity

assert set(
    config.configuration_id
    for config in cache_manager.get_cached_configurations()
) == set(
    config.configuration_id for config in selected
)

print("\nFPTAS-FACC cache integration test PASSED!")
