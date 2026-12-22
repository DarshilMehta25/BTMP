from types import SimpleNamespace

from main import build_simulation
from Classes.BaselineModelClasses.AirMUA import (
    AirMUAAllocator,
    AirMUASelectionAdapter,
)
from Classes.BaselineModelClasses.ProfitDrivenCachePolicy import (
    ProfitDrivenCachePolicy,
)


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
        _cand(1, 50, 40, 40.0),
        _cand(1, 25, 20, 35.0),
    ]
    selected = allocator.allocate(candidates)
    assert len(selected) == 1
    assert selected[0].compute_allocation == 25
    assert selected[0].bandwidth_allocation == 20


def test_airmua_standalone_end_to_end_without_fasra_or_fairness_cache():
    args = SimpleNamespace(
        slots=200,
        seed=42,
        selection_algorithm="airmua",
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
    assert isinstance(sim.fasra, AirMUASelectionAdapter)
    assert isinstance(sim.cache_policy, ProfitDrivenCachePolicy)
    assert components["lr_pdh"] is None

    summary = sim.run_simulation(200)
    metrics = summary["metrics"]
    assert summary["total_slots"] == 200
    assert summary["total_profit"] > 0.0
    assert 0.0 < metrics["admission_ratio"] < 1.0
    assert 0.0 < metrics["cache_hit_ratio"] <= 1.0
    assert metrics["mean_epoch_service_time_s"] > 0.0
    cached = components["edge_server"].get_all_cached_configurations()
    assert len(cached) <= 5
    assert len({c.service_class_id for c in cached}) == len(cached)
