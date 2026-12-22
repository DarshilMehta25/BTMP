from types import SimpleNamespace

from experiment_setup import create_experiment_setup
from main import build_simulation
from run_baseline_comparison import ALGORITHMS
from Classes.SimulationClasses.ExperimentRunner import ExperimentRunner
from Classes.BaselineModelClasses.IMPAC import IMPACOptimizer, IMPACSelectionAdapter
from Classes.BaselineModelClasses.RAPTOR import RAPTOROptimizer, RAPTORSelectionAdapter
from Classes.BaselineModelClasses.ProfitDrivenCachePolicy import ProfitDrivenCachePolicy
from Classes.RequestAndCommunicationClasses.ServiceRequest import ServiceRequest


def test_baseline_algorithm_registry_excludes_fptas_fasra_variations():
    assert set(ALGORITHMS.keys()) == {
        "FPTAS-FACC + FASRA",
        "DisCNN",
        "AirMUA",
        "IMPAC",
        "RAPTOR",
    }
    assert set(ExperimentRunner.DEFAULT_ALGORITHMS) == set(ALGORITHMS.keys())


def test_profit_driven_cache_policy_ignores_fairness_and_respects_capacity():
    configs = [
        SimpleNamespace(configuration_id="C_1", service_class_id=1, storage=60.0),
        SimpleNamespace(configuration_id="C_2", service_class_id=1, storage=40.0),
        SimpleNamespace(configuration_id="C_3", service_class_id=2, storage=60.0),
        SimpleNamespace(configuration_id="C_4", service_class_id=3, storage=60.0),
    ]
    policy = ProfitDrivenCachePolicy(cache_capacity=120.0, one_per_class=True)
    selected = policy.select_placement(
        configs,
        predicted_profit={"C_1": 10.0, "C_2": 30.0, "C_3": 25.0, "C_4": 18.0},
        installation_costs={"C_1": 1.0, "C_2": 1.0, "C_3": 1.0, "C_4": 1.0},
        eviction_costs={"C_1": 0.1, "C_2": 0.1, "C_3": 0.1, "C_4": 0.1},
        previous_cached_configuration_ids=[],
    )
    assert {c.configuration_id for c in selected} == {"C_2", "C_3"}
    assert len({c.service_class_id for c in selected}) == len(selected)
    assert sum(c.storage for c in selected) <= 120.0


def test_impac_respects_capacity_and_updates_delay_queues():
    setup = create_experiment_setup()
    server = setup["edge_server"]
    # Cache C_4 (VGG16 q=0.25, 128.09 MB) and C_9 (VGG19 q=0.25, 133.15 MB)
    server.add_cached_configuration(setup["configurations"][3])
    server.add_cached_configuration(setup["configurations"][8])
    levels = [(200, 40), (320, 70), (440, 100)]
    impac = IMPACOptimizer(server, levels, delay_target=4.5, random_seed=42)

    requests = [
        ServiceRequest(
            request_id=1,
            service_class_id=1,
            minimum_accuracy=0.80,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.0,
            local_cost=6.0,
            device_costs={"C_4": 3.3},
            model_id="M_1",
            model_name="VGG16",
        ),
        ServiceRequest(
            request_id=2,
            service_class_id=2,
            minimum_accuracy=0.86,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.0,
            local_cost=6.5,
            device_costs={"C_9": 3.5},
            model_id="M_2",
            model_name="VGG19",
        ),
    ]

    _, selected, _ = impac.optimize(requests)
    assert len(selected) >= 1
    assert sum(opt.compute_allocation for opt in selected) <= server.computation
    assert sum(opt.bandwidth_allocation for opt in selected) <= server.bandwidth
    assert set(impac.delay_queues.keys()) <= {1, 2}


def test_raptor_sgp_respects_capacity_and_produces_positive_prices():
    setup = create_experiment_setup()
    server = setup["edge_server"]
    server.add_cached_configuration(setup["configurations"][3])  # C_4 VGG16 q=0.25
    server.add_cached_configuration(setup["configurations"][8])  # C_9 VGG19 q=0.25
    levels = [(200, 40), (320, 70), (440, 100)]
    raptor = RAPTOROptimizer(server, levels)

    requests = [
        ServiceRequest(
            request_id=1,
            service_class_id=1,
            minimum_accuracy=0.80,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.0,
            local_cost=6.0,
            device_costs={"C_4": 3.3},
            model_id="M_1",
            model_name="VGG16",
        ),
        ServiceRequest(
            request_id=2,
            service_class_id=2,
            minimum_accuracy=0.86,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.0,
            local_cost=6.5,
            device_costs={"C_9": 3.5},
            model_id="M_2",
            model_name="VGG19",
        ),
    ]

    _, selected, _ = raptor.optimize(requests)
    assert len(selected) >= 1
    assert sum(opt.compute_allocation for opt in selected) <= server.computation
    assert sum(opt.bandwidth_allocation for opt in selected) <= server.bandwidth
    assert raptor.last_diagnostics["pi_c"] > 0.0
    assert raptor.last_diagnostics["pi_r"] > 0.0


def test_impac_and_raptor_end_to_end_simulation_runs():
    for algo, adapter_cls in (
        ("impac", IMPACSelectionAdapter),
        ("raptor", RAPTORSelectionAdapter),
    ):
        args = SimpleNamespace(
            slots=200,
            seed=42,
            selection_algorithm=algo,
            allocation_mode="independent",
            cache_algorithm="profit-only",
            fairness_profile="equal",
            arrival_rate=0.10,
            cache_capacity=500.0,
            compute_capacity=800.0,
            bandwidth_capacity=200.0,
            V=10.0,
            epsilon=0.1,
            lr_iterations=10,
            demand_wave_amplitude=0.40,
            runtime_overhead_mean=0.03,
            runtime_jitter_std=0.08,
            quiet=True,
        )
        components = build_simulation(args)
        sim = components["simulation"]
        assert isinstance(sim.fasra, adapter_cls)
        assert isinstance(sim.cache_policy, ProfitDrivenCachePolicy)
        summary = sim.run_simulation(200)
        assert summary["total_slots"] == 200
        assert summary["total_profit"] > 0.0
        assert 0.0 < summary["metrics"]["admission_ratio"] <= 1.0
        cached = components["edge_server"].get_all_cached_configurations()
        assert len(cached) <= 5
        assert len({c.service_class_id for c in cached}) == len(cached)
