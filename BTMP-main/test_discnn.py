from types import SimpleNamespace

from experiment_setup import create_experiment_setup
from main import build_simulation
from Classes.BaselineModelClasses.DisCNN import (
    SRA,
    SUM,
    MUMS,
    DisCNNCachePolicy,
    DisCNNSelectionAdapter,
)
from Classes.RequestAndCommunicationClasses.ServiceRequest import ServiceRequest


def test_sra_respects_capacity_and_deadline():
    setup = create_experiment_setup()
    configs = [setup["configurations"][0], setup["configurations"][1]]  # Class 1: C_1, C_2
    sra = SRA(
        compute_capacity=100.0,
        bandwidth_capacity=100.0,
        compute_cost=0.01,
        bandwidth_cost=0.01,
        allocation_levels=[(25, 20), (40, 35), (55, 50)],
    )
    requests = [
        ServiceRequest(
            request_id=1,
            service_class_id=1,
            minimum_accuracy=0.88,
            deadline=1.30,
            spectral_efficiency=2.0,
            local_inference_time=0.07,
            local_cost=6.0,
            device_costs={"C_1": 3.3, "C_2": 3.0},
        ),
        ServiceRequest(
            request_id=2,
            service_class_id=1,
            minimum_accuracy=0.95,
            deadline=1.30,
            spectral_efficiency=2.0,
            local_inference_time=0.09,
            local_cost=7.0,
            device_costs={"C_1": 3.5, "C_2": 3.2},
        ),
    ]
    total_utility, selected = sra.allocate(requests, configs)
    assert total_utility > 0.0
    assert len(selected) == 2
    assert sum(opt.compute_allocation for opt in selected) <= 100.0
    assert sum(opt.bandwidth_allocation for opt in selected) <= 100.0
    assert selected[1].configuration_id == "C_2"


def test_sum_selects_highest_utility_to_resource_offloaders():
    setup = create_experiment_setup()
    configs = [setup["configurations"][0]]  # C_1
    sra = SRA(
        compute_capacity=50.0,
        bandwidth_capacity=40.0,
        compute_cost=0.01,
        bandwidth_cost=0.01,
        allocation_levels=[(25, 20), (50, 40)],
    )
    sum_opt = SUM(sra)
    requests = [
        ServiceRequest(
            request_id=1,
            service_class_id=1,
            minimum_accuracy=0.86,
            deadline=1.4,
            spectral_efficiency=2.0,
            local_inference_time=0.07,
            local_cost=5.0,
            device_costs={"C_1": 3.5},
        ),
        ServiceRequest(
            request_id=2,
            service_class_id=1,
            minimum_accuracy=0.86,
            deadline=1.4,
            spectral_efficiency=2.0,
            local_inference_time=0.07,
            local_cost=8.0,
            device_costs={"C_1": 3.0},
        ),
    ]
    utility, offloaders, options = sum_opt.select_offloaders(requests, configs)
    assert utility > 0.0
    assert [req.request_id for req in offloaders] == [2, 1]
    assert sum(opt.compute_allocation for opt in options) <= 50.0


def test_mums_respects_cache_storage_limit():
    setup = create_experiment_setup(cache_capacity=50.0)
    configs = setup["configurations"]
    sra = SRA(
        compute_capacity=100.0,
        bandwidth_capacity=100.0,
        allocation_levels=[(25, 20), (40, 35), (55, 50)],
    )
    sum_opt = SUM(sra)
    mums = MUMS(sum_opt, cache_capacity=50.0)
    rep = [
        ServiceRequest(
            request_id=1,
            service_class_id=1,
            minimum_accuracy=0.90,
            deadline=1.5,
            spectral_efficiency=2.0,
            local_inference_time=0.08,
            local_cost=6.5,
            device_costs={"C_1": 3.3, "C_2": 3.0},
        ),
        ServiceRequest(
            request_id=2,
            service_class_id=2,
            minimum_accuracy=0.90,
            deadline=1.5,
            spectral_efficiency=2.0,
            local_inference_time=0.08,
            local_cost=7.0,
            device_costs={"C_3": 3.5, "C_4": 3.2},
        ),
    ]
    selected, _, final_u = mums.select_models(configs, rep)
    assert selected
    assert sum(c.storage for c in selected) <= 50.0
    assert final_u > 0.0


def test_discnn_end_to_end_simulation_run():
    args = SimpleNamespace(
        slots=200,
        seed=42,
        selection_algorithm="discnn",
        allocation_mode="independent",
        cache_algorithm="mums",
        fairness_profile="equal",
        arrival_rate=0.10,
        cache_capacity=120.0,
        compute_capacity=100.0,
        bandwidth_capacity=100.0,
        V=10.0,
        epsilon=0.1,
        lr_iterations=10,
        demand_wave_amplitude=0.40,
        runtime_overhead_mean=0.03,
        runtime_jitter_std=0.08,
        quiet=True,
    )
    components = build_simulation(args)
    summary = components["simulation"].run_simulation(200)
    metrics = summary["metrics"]
    assert summary["total_slots"] == 200
    assert summary["total_profit"] > 0.0
    assert 0.0 < metrics["admission_ratio"] < 1.0
    assert 0.0 < metrics["cache_hit_ratio"] < 1.0
    assert metrics["mean_epoch_service_time_s"] > 0.0
