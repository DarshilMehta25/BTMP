"""Five-class experiment configuration grounded in Quantized_Models.csv and DisCNN Table II.

Five DNN models (VGG16, VGG19, AlexNet, ResNet50, MobileNetV2), one per
service class, each with five quantization configurations (q = 1.0, 0.75, 0.5,
0.25, 0.125), yielding 25 configurations in total. Edge cache placement selects
at most 5 configurations (at most one per service class).

Physical simulation units (DisCNN paper, Section VI-A / Table II):
- End-device local computation capacity f_i^l: [10, 15] GFLOPS
- Edge server computation capacity F: 800 GFLOPS
- Edge server bandwidth capacity W: 200 MHz
- Task deadline t_i: [3.0, 6.0] seconds
- Configuration computation load: GFLOPs; feature-map size: Mbits
"""

from Classes.InfraAndDNNModelClass.EdgeServer import EdgeServer
from Classes.InfraAndDNNModelClass.ServiceClass import ServiceClass
from Classes.InfraAndDNNModelClass.EndDevice import EndDevice
from Classes.InfraAndDNNModelClass.Configuration import Configuration
from Classes.InfraAndDNNModelClass.DNNModel import DNNModel


FAIRNESS_PROFILES = {
    "equal": [0.80, 0.80, 0.80, 0.80, 0.80],
    "heterogeneous": [0.90, 0.85, 0.80, 0.75, 0.70],
}

# Exact (quantization_level, storage_MB, accuracy_fraction) from Quantized_Models.csv,
# paired with base FP32 task computation load (GFLOPs) and feature-map size (Mbits).
QUANTIZED_MODEL_CATALOG = [
    (
        1,
        "M_1",
        "VGG16",
        480.0,
        125.0,
        [
            (1.0, 512.35, 0.8641),
            (0.75, 384.26, 0.8641),
            (0.5, 256.18, 0.8641),
            (0.25, 128.09, 0.8632),
            (0.125, 64.04, 0.6610),
        ],
    ),
    (
        2,
        "M_2",
        "VGG19",
        600.0,
        140.0,
        [
            (1.0, 532.62, 0.8734),
            (0.75, 399.46, 0.8734),
            (0.5, 266.31, 0.8734),
            (0.25, 133.15, 0.8729),
            (0.125, 66.58, 0.8538),
        ],
    ),
    (
        3,
        "M_3",
        "AlexNet",
        200.0,
        70.0,
        [
            (1.0, 217.61, 0.8182),
            (0.75, 163.21, 0.8182),
            (0.5, 108.80, 0.8182),
            (0.25, 54.40, 0.8181),
            (0.125, 27.20, 0.7599),
        ],
    ),
    (
        4,
        "M_4",
        "ResNet50",
        320.0,
        95.0,
        [
            (1.0, 89.75, 0.9197),
            (0.75, 67.32, 0.9197),
            (0.5, 44.88, 0.9198),
            (0.25, 22.44, 0.9186),
            (0.125, 11.22, 0.2932),
        ],
    ),
    (
        5,
        "M_5",
        "MobileNetV2",
        140.0,
        55.0,
        [
            (1.0, 8.53, 0.8966),
            (0.75, 6.40, 0.8966),
            (0.5, 4.27, 0.8966),
            (0.25, 2.13, 0.8919),
            (0.125, 1.07, 0.1351),
        ],
    ),
]


def create_experiment_setup(
    fairness_profile="equal",
    cache_capacity=500.0,
    compute_capacity=800.0,
    bandwidth_capacity=200.0,
    compute_cost=0.00125,
    bandwidth_cost=0.005,
):
    """Build the 5-class, 5-DNN-model, 25-configuration, 10-device MEC setup."""
    if fairness_profile not in FAIRNESS_PROFILES:
        raise ValueError(
            f"Unknown fairness_profile '{fairness_profile}'. "
            f"Expected one of {tuple(FAIRNESS_PROFILES)}."
        )

    targets = FAIRNESS_PROFILES[fairness_profile]

    # ------------------------------------------------
    # 1. SERVICE CLASSES (K = 5, 1 demanded DNN model each)
    # ------------------------------------------------
    class_specs = [
        (1, "Class_1_VGG16",       0.65, targets[0], 5, "M_1", "VGG16"),
        (2, "Class_2_VGG19",       0.84, targets[1], 4, "M_2", "VGG19"),
        (3, "Class_3_AlexNet",     0.74, targets[2], 3, "M_3", "AlexNet"),
        (4, "Class_4_ResNet50",    0.85, targets[3], 2, "M_4", "ResNet50"),
        (5, "Class_5_MobileNetV2", 0.82, targets[4], 1, "M_5", "MobileNetV2"),
    ]
    service_classes = [
        ServiceClass(
            service_class_id=cid,
            service_name=name,
            minimum_accuracy=min_acc,
            minimum_completion_ratio=target_qk,
            priority=priority,
            model_id=model_id,
            model_name=model_name,
        )
        for cid, name, min_acc, target_qk, priority, model_id, model_name in class_specs
    ]

    # ------------------------------------------------
    # 2. END DEVICES (10 total, 2 per class, f_i^l in [10, 15] GFLOPS)
    # ------------------------------------------------
    local_split_gflops = 12.0
    device_specs = [
        ("ED_1",  10.0, round(local_split_gflops / 10.0, 4), 0.55, 1, 6.0, 3.0),
        ("ED_2",  12.0, round(local_split_gflops / 12.0, 4), 0.65, 1, 7.0, 3.2),
        ("ED_3",  10.5, round(local_split_gflops / 10.5, 4), 0.60, 2, 6.5, 3.2),
        ("ED_4",  13.0, round(local_split_gflops / 13.0, 4), 0.70, 2, 7.5, 3.4),
        ("ED_5",  11.0, round(local_split_gflops / 11.0, 4), 0.60, 3, 5.8, 2.9),
        ("ED_6",  13.5, round(local_split_gflops / 13.5, 4), 0.75, 3, 6.8, 3.1),
        ("ED_7",  11.5, round(local_split_gflops / 11.5, 4), 0.65, 4, 5.5, 2.8),
        ("ED_8",  14.5, round(local_split_gflops / 14.5, 4), 0.80, 4, 6.5, 3.0),
        ("ED_9",  12.5, round(local_split_gflops / 12.5, 4), 0.70, 5, 5.2, 2.7),
        ("ED_10", 15.0, round(local_split_gflops / 15.0, 4), 0.85, 5, 6.2, 2.9),
    ]
    devices = [
        EndDevice(dev_id, local_comp, local_time, comm_power, cid)
        for dev_id, local_comp, local_time, comm_power, cid, _, _ in device_specs
    ]

    # ------------------------------------------------
    # 3. LOCAL INFERENCE COSTS (normalized credits)
    # ------------------------------------------------
    local_costs = {
        dev_id: local_cost
        for dev_id, _, _, _, _, local_cost, _ in device_specs
    }

    # ------------------------------------------------
    # 4. DNN MODELS (5 models from Quantized_Models.csv)
    # ------------------------------------------------
    models = [
        DNNModel(model_id=model_id, model_name=model_name, service_class_id=cid)
        for cid, model_id, model_name, _, _, _ in QUANTIZED_MODEL_CATALOG
    ]
    models_by_class = {model.service_class_id: model for model in models}

    # ------------------------------------------------
    # 5. CONFIGURATIONS (25 total, 5 quantization levels per model)
    # ------------------------------------------------
    configurations = []
    configs_by_class = {cid: [] for cid in range(1, 6)}
    cfg_counter = 0
    for cid, model_id, _, base_comp_gflops, base_fmap_mbits, variants in QUANTIZED_MODEL_CATALOG:
        for q_level, storage_mb, accuracy in variants:
            cfg_counter += 1
            cfg_id = f"C_{cfg_counter}"
            scale = 0.55 + 0.45 * q_level
            compute_demand = round(base_comp_gflops * scale, 2)
            feature_map = round(base_fmap_mbits * scale, 2)
            install_time = round(0.015 * storage_mb, 4)
            install_energy = round(35.0 * install_time, 4)
            interruption_loss = round(0.004 * storage_mb, 4)
            cfg = Configuration(
                configuration_id=cfg_id,
                model_id=model_id,
                service_class_id=cid,
                storage=storage_mb,
                accuracy=accuracy,
                computation=compute_demand,
                feature_map_size=feature_map,
                download_size=storage_mb,
                installation_time=install_time,
                installation_energy=install_energy,
                eviction_cost=0.01,
                interruption_loss=interruption_loss,
                quantization=q_level,
            )
            configurations.append(cfg)
            configs_by_class[cid].append(cfg)
            models_by_class[cid].add_configuration(cfg)

    # ------------------------------------------------
    # 6. EDGE SERVER (S=500 MB, F=800 GFLOPS, W=200 MHz)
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
    # 7. WORKLOAD METADATA DEFAULTS (DisCNN Table II deadlines 3-6 s)
    # ------------------------------------------------
    arrival_rates = {1: 0.10, 2: 0.10, 3: 0.10, 4: 0.10, 5: 0.10}
    accuracy_ranges = {
        1: (0.65, 0.8641),   # VGG16
        2: (0.84, 0.8734),   # VGG19
        3: (0.74, 0.8182),   # AlexNet
        4: (0.85, 0.9198),   # ResNet50
        5: (0.82, 0.8966),   # MobileNetV2
    }
    deadline_ranges = {
        1: (3.0, 6.0),
        2: (3.0, 6.0),
        3: (3.0, 6.0),
        4: (3.0, 6.0),
        5: (3.0, 6.0),
    }
    spectral_efficiency_range = (1.4, 2.6)

    quant_cost_premium = {
        1.0: 0.00,
        0.75: 0.10,
        0.5: 0.20,
        0.25: 0.30,
        0.125: 0.45,
    }
    device_costs = {}
    for dev_id, _, _, _, cid, _, base_dev_cost in device_specs:
        device_costs[dev_id] = {
            cfg.configuration_id: round(base_dev_cost + quant_cost_premium[cfg.quantization], 2)
            for cfg in configs_by_class[cid]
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
