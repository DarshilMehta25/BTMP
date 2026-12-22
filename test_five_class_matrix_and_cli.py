from types import SimpleNamespace

from experiment_setup import create_experiment_setup
from Classes.CacheManagementClasses.FPTASFACC import FPTASFACC
from Classes.ProposedOptimizationAlgorithmClasses.LRPDH import LRPDH
from Classes.ProposedOptimizationAlgorithmClasses.CandidateOption import CandidateOption
from Classes.RequestAndCommunicationClasses.LatencyCalculator import LatencyCalculator
from Classes.RequestAndCommunicationClasses.RequestGenerator import RequestGenerator
from Classes.RequestAndCommunicationClasses.ServiceRequest import ServiceRequest
from Classes.SimulationClasses.InferenceExecutor import InferenceExecutor


def test_five_class_matrix_setup_values():
    equal = create_experiment_setup(fairness_profile="equal")
    hetero = create_experiment_setup(fairness_profile="heterogeneous")

    assert len(equal["service_classes"]) == 5
    assert len(equal["devices"]) == 10
    assert len(equal["models"]) == 5
    assert len(equal["configurations"]) == 25

    assert [m.model_name for m in equal["models"]] == [
        "VGG16", "VGG19", "AlexNet", "ResNet50", "MobileNetV2"
    ]
    assert [sc.model_name for sc in equal["service_classes"]] == [
        "VGG16", "VGG19", "AlexNet", "ResNet50", "MobileNetV2"
    ]

    assert [sc.minimum_completion_ratio for sc in equal["service_classes"]] == [
        0.80, 0.80, 0.80, 0.80, 0.80
    ]
    assert [sc.minimum_completion_ratio for sc in hetero["service_classes"]] == [
        0.90, 0.85, 0.80, 0.75, 0.70
    ]

    # Verify exact CSV storage & accuracy for each of the 5 models (5 quantization configs each)
    assert len([c for c in equal["configurations"] if c.model_id == "M_1"]) == 5
    assert [c.storage for c in equal["configurations"][:5]] == [
        512.35, 384.26, 256.18, 128.09, 64.04
    ]
    assert [c.accuracy for c in equal["configurations"][:5]] == [
        0.8641, 0.8641, 0.8641, 0.8632, 0.6610
    ]
    assert [c.quantization for c in equal["configurations"][:5]] == [
        1.0, 0.75, 0.5, 0.25, 0.125
    ]

    server = equal["edge_server"]
    assert server.storage == 500.0
    assert server.computation == 800.0
    assert server.bandwidth == 200.0
    assert all(10.0 <= d.local_computation <= 15.0 for d in equal["devices"])
    assert all(r == (3.0, 6.0) for r in equal["deadline_ranges"].values())


def test_fptas_one_per_class_enforces_single_variant_per_class():
    configs = [
        SimpleNamespace(configuration_id="C_1", service_class_id=1, storage=20.0),
        SimpleNamespace(configuration_id="C_2", service_class_id=1, storage=25.0),
        SimpleNamespace(configuration_id="C_3", service_class_id=2, storage=25.0),
        SimpleNamespace(configuration_id="C_4", service_class_id=2, storage=30.0),
    ]
    optimizer = FPTASFACC(cache_capacity=120.0, epsilon=0.1, V=10.0, one_per_class=True)
    selected, _, _ = optimizer.optimize(
        configs,
        predicted_profit={"C_1": 10, "C_2": 15, "C_3": 12, "C_4": 18},
        predicted_completions={"C_1": 4, "C_2": 5, "C_3": 4, "C_4": 6},
        fairness_queues={1: 1.0, 2: 1.0},
    )
    class_ids = [c.service_class_id for c in selected]
    assert len(class_ids) == len(set(class_ids))


def test_lrpdh_max_iterations_controls_loop():
    options = [
        CandidateOption(
            request=SimpleNamespace(request_id=1, service_class_id=1),
            configuration=SimpleNamespace(configuration_id="C_1"),
            compute_allocation=25,
            bandwidth_allocation=20,
            reward=50.0,
        )
    ]
    lr_2 = LRPDH(100, 100, [0.1, 0.08, 0.06, 0.05], max_iterations=2)
    lr_2.optimize(options)
    diag = lr_2.get_diagnostics()
    assert diag["max_iterations"] == 2
    assert diag["last_iterations_executed"] == 2
    assert diag["inner_iterations"] == 2


def test_inference_executor_stochastic_jitter_causes_realistic_misses():
    setup = create_experiment_setup()
    cfg = setup["configurations"][0]  # VGG16 q=1.0: computation=480.0 GFLOPs, feature_map=125.0 Mbits
    executor = InferenceExecutor(
        LatencyCalculator(),
        runtime_overhead_mean=0.04,
        runtime_jitter_std=0.09,
        random_seed=42,
        slot_duration_units=6.0,
        seconds_per_latency_unit=1.0,
    )
    # Base latency with (200 GFLOPS, 40 MHz): 1.2 + 480/200 + 125/(2*40) = 1.2 + 2.4 + 1.5625 = 5.1625 s
    # With deadline 5.35 s, jitter causes some successes and some misses.
    outcomes = []
    for idx in range(50):
        req = ServiceRequest(
            request_id=idx + 1,
            service_class_id=1,
            minimum_accuracy=0.85,
            deadline=5.35,
            spectral_efficiency=2.0,
            local_inference_time=1.20,
            local_cost=6.0,
            device_costs={"C_1": 3.0},
        )
        req.mark_as_accepted("C_1")
        req.allocated_computation = 200
        req.allocated_bandwidth = 40
        outcomes.append(executor.execute_request(req, cfg))
    assert any(outcomes) and not all(outcomes)


def test_request_generator_demand_wave_preserves_mean_rate():
    setup = create_experiment_setup()
    gen = RequestGenerator(
        service_classes=setup["service_classes"],
        devices=setup["devices"],
        arrival_rates=setup["arrival_rates"],
        accuracy_ranges=setup["accuracy_ranges"],
        deadline_ranges=setup["deadline_ranges"],
        spectral_efficiency_range=setup["spectral_efficiency_range"],
        device_costs=setup["device_costs"],
        random_seed=42,
        local_costs=setup["local_costs"],
        epoch_length=20,
        demand_wave_amplitude=0.55,
        demand_wave_period_epochs=15,
    )
    counts = []
    for slot in range(600):
        counts.append(len(gen.generate_requests(slot)))
    mean_total = sum(counts) / len(counts)
    assert 0.35 < mean_total < 0.65
