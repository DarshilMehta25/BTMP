from types import SimpleNamespace

from main import build_simulation
from Classes.BaselineModelClasses.AirMUA import AirMUAAllocator, AirMUAFASRA


def _cand(request_id, compute, bandwidth, reward):
    return SimpleNamespace(
        request_id=request_id,
        request=SimpleNamespace(request_id=request_id, service_class_id=1),
        configuration=SimpleNamespace(configuration_id="C_1"),
        compute_allocation=compute,
        bandwidth_allocation=bandwidth,
        reward=reward,
    )


def test_airmua_demand_dominance_and_allocation_order():
    allocator = AirMUAAllocator(
        compute_capacity=100.0,
        bandwidth_capacity=100.0,
        compute_weight=0.5,
        bandwidth_weight=0.5,
    )
    # Request 1 has kappa = max(60/100, 50/100) = 0.60
    # Request 2 has kappa = max(25/100, 20/100) = 0.25
    # Request 3 has kappa = max(40/100, 35/100) = 0.40
    # AirMUA allocates in non-decreasing order of kappa: req 2, then req 3;
    # req 1 (60, 50) no longer fits in remaining (35, 45).
    candidates = [
        _cand(1, 60, 50, 80.0),
        _cand(2, 25, 20, 20.0),
        _cand(3, 40, 35, 30.0),
    ]
    selected = allocator.allocate(candidates)
    assert [opt.request_id for opt in selected] == [2, 3]
    summary = allocator.get_resource_summary()
    assert summary["used_compute"] == 65.0
    assert summary["used_bandwidth"] == 55.0
    assert summary["unused_compute"] == 35.0
    assert summary["unused_bandwidth"] == 45.0


def test_airmua_picks_minimum_dominance_option_per_request():
    allocator = AirMUAAllocator(compute_capacity=100.0, bandwidth_capacity=80.0)
    candidates = [
        _cand(1, 50, 40, 40.0),  # kappa = max(0.50, 0.50) = 0.50
        _cand(1, 25, 20, 35.0),  # kappa = max(0.25, 0.25) = 0.25 -> chosen
    ]
    selected = allocator.allocate(candidates)
    assert len(selected) == 1
    assert selected[0].compute_allocation == 25
    assert selected[0].bandwidth_allocation == 20


def test_airmua_fasra_end_to_end_simulation_run():
    args = SimpleNamespace(
        slots=200,
        seed=42,
        selection_algorithm="airmua",
        allocation_mode="independent",
        cache_algorithm="fptas",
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
    assert isinstance(components["simulation"].fasra, AirMUAFASRA)
    summary = components["simulation"].run_simulation(200)
    metrics = summary["metrics"]
    assert summary["total_slots"] == 200
    assert summary["total_profit"] > 0.0
    assert 0.0 < metrics["admission_ratio"] < 1.0
    assert 0.0 < metrics["cache_hit_ratio"] < 1.0
    assert metrics["mean_epoch_service_time_s"] > 0.0
