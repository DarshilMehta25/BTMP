
from Classes.InfraAndDNNModelClass.EdgeServer import EdgeServer
from Classes.InfraAndDNNModelClass.ServiceClass import ServiceClass
from Classes.InfraAndDNNModelClass.EndDevice import EndDevice
from Classes.InfraAndDNNModelClass.Configuration import Configuration
from Classes.InfraAndDNNModelClass.DNNModel import DNNModel


def create_experiment_setup():

    # ------------------------------------------------
    # 1. SERVICE CLASSES
    # ------------------------------------------------

    service_classes = [
        ServiceClass(
            service_class_id=1,
            service_name="Class_1",
            minimum_accuracy=0.80,
            minimum_completion_ratio=0.80,
            priority=1
        ),

        ServiceClass(
            service_class_id=2,
            service_name="Class_2",
            minimum_accuracy=0.90,
            minimum_completion_ratio=0.80,
            priority=2
        )
    ]

    # ------------------------------------------------
    # 2. END DEVICES
    # ------------------------------------------------

    devices = [
        EndDevice("ED_1", 10, 0.08, 0.5, 1),
        EndDevice("ED_2", 12, 0.07, 0.6, 1),
        EndDevice("ED_3", 15, 0.06, 0.7, 2),
        EndDevice("ED_4", 18, 0.05, 0.8, 2)
    ]

    # ------------------------------------------------
    # 3. LOCAL INFERENCE COSTS
    # ------------------------------------------------
    # Illustrative values only.
    # Replace with measured or justified experimental values.

    local_costs = {
        "ED_1": 5.0,
        "ED_2": 6.0,
        "ED_3": 7.0,
        "ED_4": 8.0
    }

    # ------------------------------------------------
    # 4. DNN MODELS
    # ------------------------------------------------

    model_1 = DNNModel(
        model_id="M_1",
        model_name="Model_1",
        service_class_id=1
    )

    model_2 = DNNModel(
        model_id="M_2",
        model_name="Model_2",
        service_class_id=2
    )

    # ------------------------------------------------
    # 5. CONFIGURATIONS
    # ------------------------------------------------

    # Model sizes are representative values (MB) within the CNN size range
    # discussed in Appendix B. Installation profiles are explicit assumptions.
    configurations = [
        Configuration("C_1", "M_1", 1, 30.0, 0.85, 20, 5,
                      download_size=30.0, installation_time=0.45,
                      installation_energy=15.75, eviction_cost=0.01,
                      interruption_loss=0.12),
        Configuration("C_2", "M_1", 1, 40.0, 0.95, 35, 8,
                      download_size=40.0, installation_time=0.60,
                      installation_energy=21.00, eviction_cost=0.01,
                      interruption_loss=0.16),
        Configuration("C_3", "M_2", 2, 35.0, 0.92, 25, 6,
                      download_size=35.0, installation_time=0.525,
                      installation_energy=18.375, eviction_cost=0.01,
                      interruption_loss=0.14),
        Configuration("C_4", "M_2", 2, 50.0, 0.98, 40, 10,
                      download_size=50.0, installation_time=0.75,
                      installation_energy=26.25, eviction_cost=0.01,
                      interruption_loss=0.20),
    ]

    for config in configurations:
        if config.service_class_id == 1:
            model_1.add_configuration(config)
        else:
            model_2.add_configuration(config)

    models = [model_1, model_2]

    # ------------------------------------------------
    # 6. EDGE SERVER
    # ------------------------------------------------

    edge_server = EdgeServer(
        server_id="ES_1",
        storage=100,
        computation=100,
        bandwidth=100,
        compute_cost=0.01,
        bandwidth_cost=0.01
    )

    # ------------------------------------------------
    # 7. RETURN EXPERIMENT SETUP
    # ------------------------------------------------

    return {
        "service_classes": service_classes,
        "devices": devices,
        "local_costs": local_costs,
        "models": models,
        "configurations": configurations,
        "edge_server": edge_server
    }
