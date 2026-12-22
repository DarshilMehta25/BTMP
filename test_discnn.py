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
    configs = [setup["configurations"][3], setup["configurations"][4]]  # VGG16: C_4 (q=0.25), C_5 (q=0.125)
    sra = SRA(
        compute_capacity=800.0,
        bandwidth_capacity=200.0,
        compute_cost=0.00125,
        bandwidth_cost=0.005,
        allocation_levels=[(200, 40), (320, 70), (440, 100)],
    )
    requests = [
        ServiceRequest(
            request_id=1,
            service_class_id=1,
            minimum_accuracy=0.66,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.20,
            local_cost=6.0,
            device_costs={"C_4": 3.3, "C_5": 3.45},
        ),
        ServiceRequest(
            request_id=2,
            service_class_id=1,
            minimum_accuracy=0.86,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.00,
            local_cost=7.0,
            device_costs={"C_4": 3.5, "C_5": 3.65},
        ),
    ]
    total_utility, selected = sra.allocate(requests, configs)
    assert total_utility > 0.0
    assert len(selected) == 2
    assert sum(opt.compute_allocation for opt in selected) <= 800.0
    assert sum(opt.bandwidth_allocation for opt in selected) <= 200.0
    assert selected[1].configuration_id == "C_4"


def test_sum_selects_highest_utility_to_resource_offloaders():
    setup = create_experiment_setup()
    configs = [setup["configurations"][3]]  # C_4 (VGG16 q=0.25)
    sra = SRA(
        compute_capacity=400.0,
        bandwidth_capacity=100.0,
        compute_cost=0.00125,
        bandwidth_cost=0.005,
        allocation_levels=[(200, 40), (400, 100)],
    )
    sum_opt = SUM(sra)
    requests = [
        ServiceRequest(
            request_id=1,
            service_class_id=1,
            minimum_accuracy=0.80,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.00,
            local_cost=5.0,
            device_costs={"C_4": 3.5},
        ),
        ServiceRequest(
            request_id=2,
            service_class_id=1,
            minimum_accuracy=0.80,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.00,
            local_cost=8.0,
            device_costs={"C_4": 3.0},
        ),
    ]
    utility, offloaders, options = sum_opt.select_offloaders(requests, configs)
    assert utility > 0.0
    assert [req.request_id for req in offloaders] == [2, 1]
    assert sum(opt.compute_allocation for opt in options) <= 400.0


def test_mums_respects_cache_storage_limit():
    setup = create_experiment_setup(cache_capacity=150.0)
    configs = setup["configurations"]
    sra = SRA(
        compute_capacity=800.0,
        bandwidth_capacity=200.0,
        compute_cost=0.00125,
        bandwidth_cost=0.005,
        allocation_levels=[(200, 40), (320, 70), (440, 100)],
    )
    sum_opt = SUM(sra)
    mums = MUMS(sum_opt, cache_capacity=150.0, one_per_class=True)
    rep = [
        ServiceRequest(
            request_id=1,
            service_class_id=3,
            minimum_accuracy=0.80,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.00,
            local_cost=6.5,
            device_costs={"C_11": 2.9, "C_12": 3.0, "C_13": 3.1, "C_14": 3.2, "C_15": 3.35},
        ),
        ServiceRequest(
            request_id=2,
            service_class_id=4,
            minimum_accuracy=0.88,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.00,
            local_cost=7.0,
            device_costs={"C_16": 2.8, "C_17": 2.9, "C_18": 3.0, "C_19": 3.1, "C_20": 3.25},
        ),
    ]
    selected, _, final_u = mums.select_models(configs, rep)
    assert selected
    assert sum(c.storage for c in selected) <= 150.0
    assert len(selected) <= 5
    assert len({c.service_class_id for c in selected}) == len(selected)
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
    summary = components["simulation"].run_simulation(200)
    metrics = summary["metrics"]
    assert summary["total_slots"] == 200
    assert summary["total_profit"] > 0.0
    assert 0.0 < metrics["admission_ratio"] < 1.0
    assert 0.0 < metrics["cache_hit_ratio"] < 1.0
    assert metrics["mean_epoch_service_time_s"] > 0.0
