"""Five-class experiment configuration aligned with the audited parameter matrix."""

from Classes.InfraAndDNNModelClass.EdgeServer import EdgeServer
from Classes.InfraAndDNNModelClass.ServiceClass import ServiceClass
from Classes.InfraAndDNNModelClass.EndDevice import EndDevice
from Classes.InfraAndDNNModelClass.Configuration import Configuration
from Classes.InfraAndDNNModelClass.DNNModel import DNNModel


FAIRNESS_PROFILES = {
    "equal": [0.80, 0.80, 0.80, 0.80, 0.80],
    "heterogeneous": [0.90, 0.85, 0.80, 0.75, 0.70],
}


def create_experiment_setup(
    fairness_profile="equal",
    cache_capacity=120.0,
    compute_capacity=100.0,
    bandwidth_capacity=100.0,
    compute_cost=0.01,
    bandwidth_cost=0.01,
):
    """Build the five-class, ten-configuration, ten-device MEC simulation setup."""
    if fairness_profile not in FAIRNESS_PROFILES:
        raise ValueError(
            f"Unknown fairness_profile '{fairness_profile}'. "
            f"Expected one of {tuple(FAIRNESS_PROFILES)}."
        )

    targets = FAIRNESS_PROFILES[fairness_profile]

    # ------------------------------------------------
    # 1. SERVICE CLASSES (K = 5)
    # ------------------------------------------------
    class_specs = [
        (1, "Class_1", 0.85, targets[0], 5),
        (2, "Class_2", 0.85, targets[1], 4),
        (3, "Class_3", 0.80, targets[2], 3),
        (4, "Class_4", 0.75, targets[3], 2),
        (5, "Class_5", 0.75, targets[4], 1),
    ]
    service_classes = [
        ServiceClass(
            service_class_id=cid,
            service_name=name,
            minimum_accuracy=min_acc,
            minimum_completion_ratio=target_qk,
            priority=priority,
        )
        for cid, name, min_acc, target_qk, priority in class_specs
    ]

    # ------------------------------------------------
    # 2. END DEVICES (10 total, 2 per class)
    # ------------------------------------------------
    device_specs = [
        ("ED_1", 10.0, 0.07, 0.55, 1, 6.0),
        ("ED_2", 12.0, 0.09, 0.65, 1, 7.0),
        ("ED_3", 11.0, 0.08, 0.60, 2, 6.5),
        ("ED_4", 14.0, 0.10, 0.70, 2, 7.5),
        ("ED_5", 12.0, 0.07, 0.60, 3, 5.8),
        ("ED_6", 15.0, 0.09, 0.75, 3, 6.8),
        ("ED_7", 13.0, 0.08, 0.65, 4, 5.5),
        ("ED_8", 16.0, 0.11, 0.80, 4, 6.5),
        ("ED_9", 14.0, 0.08, 0.70, 5, 5.2),
        ("ED_10", 18.0, 0.10, 0.85, 5, 6.2),
    ]
    devices = [
        EndDevice(dev_id, local_comp, local_time, comm_power, cid)
        for dev_id, local_comp, local_time, comm_power, cid, _ in device_specs
    ]

    # ------------------------------------------------
    # 3. LOCAL INFERENCE COSTS (normalized credits)
    # ------------------------------------------------
    local_costs = {
        dev_id: local_cost
        for dev_id, _, _, _, _, local_cost in device_specs
    }

    # ------------------------------------------------
    # 4. DNN MODELS (5 model families, 1 per class)
    # ------------------------------------------------
    models = [
        DNNModel(model_id=f"M_{cid}", model_name=f"Model_{cid}", service_class_id=cid)
        for cid in range(1, 6)
    ]
    models_by_class = {model.service_class_id: model for model in models}

    # ------------------------------------------------
    # 5. CONFIGURATIONS (10 total, 2 per class)
    # ------------------------------------------------
    # Storage sizes (MB): [20, 25, 25, 30, 20, 30, 25, 35, 20, 30]
    # Accuracies:         [0.92, 0.98, 0.92, 0.98, 0.87, 0.93, 0.82, 0.88, 0.82, 0.88]
    # Compute workload d_kv (normalized units) and feature-map o_kv (normalized units)
    config_specs = [
        ("C_1",  "M_1", 1, 20.0, 0.92, 14.0, 4.0),
        ("C_2",  "M_1", 1, 25.0, 0.98, 22.0, 7.0),
        ("C_3",  "M_2", 2, 25.0, 0.92, 16.0, 5.0),
        ("C_4",  "M_2", 2, 30.0, 0.98, 26.0, 8.0),
        ("C_5",  "M_3", 3, 20.0, 0.87, 14.0, 4.0),
        ("C_6",  "M_3", 3, 30.0, 0.93, 24.0, 7.0),
        ("C_7",  "M_4", 4, 25.0, 0.82, 16.0, 5.0),
        ("C_8",  "M_4", 4, 35.0, 0.88, 28.0, 9.0),
        ("C_9",  "M_5", 5, 20.0, 0.82, 14.0, 4.0),
        ("C_10", "M_5", 5, 30.0, 0.88, 25.0, 8.0),
    ]

    configurations = []
    for cfg_id, model_id, cid, storage, accuracy, compute_demand, feature_map in config_specs:
        install_time = round(0.015 * storage, 4)
        install_energy = round(35.0 * install_time, 4)
        interruption_loss = round(0.004 * storage, 4)
        cfg = Configuration(
            configuration_id=cfg_id,
            model_id=model_id,
            service_class_id=cid,
            storage=storage,
            accuracy=accuracy,
            computation=compute_demand,
            feature_map_size=feature_map,
            download_size=storage,
            installation_time=install_time,
            installation_energy=install_energy,
            eviction_cost=0.01,
            interruption_loss=interruption_loss,
        )
        configurations.append(cfg)
        models_by_class[cid].add_configuration(cfg)

    # ------------------------------------------------
    # 6. EDGE SERVER (S=120, F=100, W=100)
    # ------------------------------------------------
    edge_server = EdgeServer(
        server_id="ES_1",
        storage=cache_capacity,
        computation=compute_capacity,
        bandwidth=bandwidth_capacity,
        compute_cost=compute_cost,
        bandwidth_cost=bandwidth_cost,
    )

    # ------------------------------------------------
    # 7. WORKLOAD METADATA DEFAULTS
    # ------------------------------------------------
    arrival_rates = {1: 0.10, 2: 0.10, 3: 0.10, 4: 0.10, 5: 0.10}
    accuracy_ranges = {
        1: (0.85, 0.95),
        2: (0.85, 0.95),
        3: (0.80, 0.90),
        4: (0.75, 0.85),
        5: (0.75, 0.85),
    }
    deadline_ranges = {
        1: (0.85, 1.75),
        2: (0.85, 1.75),
        3: (0.85, 1.75),
        4: (0.90, 1.80),
        5: (0.90, 1.80),
    }
    spectral_efficiency_range = (1.4, 2.6)
    device_costs = {
        "ED_1": {"C_1": 3.3, "C_2": 3.0},
        "ED_2": {"C_1": 3.5, "C_2": 3.2},
        "ED_3": {"C_3": 3.5, "C_4": 3.2},
        "ED_4": {"C_3": 3.7, "C_4": 3.4},
        "ED_5": {"C_5": 3.2, "C_6": 2.9},
        "ED_6": {"C_5": 3.4, "C_6": 3.1},
        "ED_7": {"C_7": 3.1, "C_8": 2.8},
        "ED_8": {"C_7": 3.3, "C_8": 3.0},
        "ED_9": {"C_9": 3.0, "C_10": 2.7},
        "ED_10": {"C_9": 3.2, "C_10": 2.9},
    }

    return {
        "service_classes": service_classes,
        "devices": devices,
        "local_costs": local_costs,
        "models": models,
        "configurations": configurations,
        "edge_server": edge_server,
        "arrival_rates": arrival_rates,
        "accuracy_ranges": accuracy_ranges,
        "deadline_ranges": deadline_ranges,
        "spectral_efficiency_range": spectral_efficiency_range,
        "device_costs": device_costs,
        "fairness_profile": fairness_profile,
    }
