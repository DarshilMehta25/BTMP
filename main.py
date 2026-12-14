
import argparse

from experiment_setup import create_experiment_setup

from Classes.FairnessClasses.FairnessManager import FairnessManager

from Classes.CacheManagementClasses.ConfigurationCache import ConfigurationCache
from Classes.CacheManagementClasses.CacheManager import CacheManager
from Classes.CacheManagementClasses.CacheReplacementCost import CacheReplacementCost
from Classes.CacheManagementClasses.FPTASFACC import FPTASFACC
from Classes.BaselineModelClasses.LRUCacheBaseline import LRUCacheBaseline
from Classes.BaselineModelClasses.LFUCacheBaseline import LFUCacheBaseline

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOptionGenerator import CandidateOptionGenerator
from Classes.ProposedOptimizationAlgorithmClasses.LRPDH import LRPDH
from Classes.ProposedOptimizationAlgorithmClasses.FASRA import FASRA, GreedyFASRA
from Classes.ProposedOptimizationAlgorithmClasses.GreedyResourceAllocation import GreedyResourceAllocation

from Classes.ResourceAllocationClasses.ResourceAllocator import ResourceAllocator

from Classes.RequestAndCommunicationClasses.RequestGenerator import RequestGenerator
from Classes.RequestAndCommunicationClasses.LatencyCalculator import LatencyCalculator

from Classes.SimulationClasses.InferenceExecutor import InferenceExecutor
from Classes.SimulationClasses.MetricsCollector import MetricsCollector
from Classes.SimulationClasses.EpochManager import EpochManager
from Classes.SimulationClasses.SimulationController import SimulationController


def main():
    parser = argparse.ArgumentParser(description="Fairness-aware edge simulation")
    parser.add_argument("--slots", type=int, default=10000,
                        help="Number of simulation slots (default: paper horizon 10000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for request generation")
    parser.add_argument("--selection-algorithm", choices=("lr-pdh", "greedy", "profit-only"), default="lr-pdh",
                        help="Fast-timescale selector; greedy/profit-only are comparison baselines")
    parser.add_argument("--allocation-mode", choices=("paired", "independent"), default="paired",
                        help="Use the legacy paired grid or Cartesian compute/bandwidth levels")
    parser.add_argument("--cache-algorithm", choices=("fptas", "lru", "lfu"), default="fptas",
                        help="Epoch-level cache placement algorithm")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-slot progress output")
    args = parser.parse_args()
    if args.slots <= 0:
        parser.error("--slots must be a positive integer")

    print("\n" + "=" * 60)
    print("FAIRNESS-AWARE EDGE SIMULATION")
    print("=" * 60)

    # ========================================================
    # 1. EXPERIMENT SETUP
    # ========================================================

    print("\n[1] Initializing experiment setup...")

    setup = create_experiment_setup()

    edge_server = setup["edge_server"]
    service_classes = setup["service_classes"]
    devices = setup["devices"]
    configurations = setup["configurations"]
    local_costs = setup["local_costs"]

    print("Service classes:", len(service_classes))
    print("End devices:", len(devices))
    print("DNN configurations:", len(configurations))

    # ========================================================
    # 2. FAIRNESS MANAGEMENT
    # ========================================================

    print("\n[2] Initializing fairness manager...")

    fairness_manager = FairnessManager(service_classes)

    # ========================================================
    # 3. CACHE MANAGEMENT
    # ========================================================

    print("\n[3] Initializing configuration cache...")

    configuration_cache = ConfigurationCache(edge_server)
    # Assumed Appendix-B cost parameters (profit-credit units):
    # 500 Mbps model repository link; 0.002 credits/MB transfer charge;
    # 0.03 credits/second install overhead; 35 W incremental install power;
    # 0.000002 credits/J energy tariff equivalent. Interruption loss is
    # configuration-specific and stored in each Configuration. Stateless
    # model eviction cleanup is assumed negligible (paper Appendix B permits 0).
    replacement_cost_model = CacheReplacementCost(
        download_unit_cost=0.002,
        installation_time_unit_cost=0.03,
        installation_energy_unit_cost=0.000002,
    )
    cache_manager = CacheManager(
        edge_server=edge_server,
        configuration_cache=configuration_cache,
        replacement_cost_model=replacement_cost_model,
    )
    if args.cache_algorithm == "lru":
        cache_policy = LRUCacheBaseline(configuration_cache)
    elif args.cache_algorithm == "lfu":
        cache_policy = LFUCacheBaseline(configuration_cache)
    else:
        cache_policy = None

    fptas = FPTASFACC(
        cache_capacity=edge_server.storage,
        epsilon=0.1,
        V=10
    )

    # Synthetic predictions for integration testing.
    # These must eventually be replaced by a prediction module.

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

    def cache_prediction_callback(current_epoch):

        installation_costs, eviction_costs = (
            replacement_cost_model.calculate_configuration_costs(configurations)
        )
        return {
            "configurations": configurations,
            "predicted_profit": predicted_profit,
            "predicted_completions": predicted_completions,
            "installation_costs": installation_costs,
            "eviction_costs": eviction_costs,
        }

    # ========================================================
    # 4. EPOCH MANAGEMENT
    # ========================================================

    print("\n[4] Initializing epoch manager...")

    epoch_manager = EpochManager(
        epoch_length=20,
        fptas_optimizer=fptas,
        configuration_cache=cache_manager
    )

    # ========================================================
    # 5. REQUEST GENERATION
    # ========================================================

    print("\n[5] Initializing request generator...")

    request_generator = RequestGenerator(
        service_classes=service_classes,
        devices=devices,

        # Table 4 leaves arrival rates unspecified. These are illustrative
        # lower-load inputs for the paper's equal-target q_k = 0.8 scenario;
        # fairness must still be checked from the resulting class ratios.
        arrival_rates={
            1: 0.7,
            2: 0.7
        },

        accuracy_ranges={
            1: (0.80, 0.95),
            2: (0.90, 0.98)
        },

        deadline_ranges={
            1: (1.0, 2.0),
            2: (1.0, 2.0)
        },

        spectral_efficiency_range=(1.5, 2.5),

        device_costs={
            "ED_1": {"C_1": 4, "C_2": 4},
            "ED_2": {"C_1": 4, "C_2": 4},
            "ED_3": {"C_3": 5, "C_4": 5},
            "ED_4": {"C_3": 5, "C_4": 5}
        },

        random_seed=args.seed,

        # Explicit local inference costs from experiment_setup.py
        local_costs=local_costs
    )

    # ========================================================
    # 6. CANDIDATE OPTION GENERATION
    # ========================================================

    print("\n[6] Initializing candidate option generator...")

    candidate_generator_kwargs = {
        "edge_server": edge_server,
        "fairness_manager": fairness_manager,
        "control_parameter": 10,
        "include_fairness_queue": args.selection_algorithm != "profit-only",
    }
    if args.allocation_mode == "independent":
        # Illustrative experimental levels, deliberately independent.
        candidate_generator_kwargs.update(
            compute_levels=[20, 30, 40],
            bandwidth_levels=[15, 25, 35],
        )
    else:
        candidate_generator_kwargs["allocation_levels"] = [
            (20, 20), (30, 30), (40, 40)
        ]
    candidate_generator = CandidateOptionGenerator(**candidate_generator_kwargs)

    # ========================================================
    # 7. FASRA / LR-PDH OPTIMIZATION
    # ========================================================

    print("\n[7] Initializing LR-PDH optimizer...")

    lr_pdh = LRPDH(
        compute_capacity=edge_server.computation,
        bandwidth_capacity=edge_server.bandwidth,
        step_sizes=[
            0.10,
            0.08,
            0.06,
            0.05,
            0.04,
            0.03,
            0.02,
            0.015,
            0.01,
            0.008
        ]
    )

    if args.selection_algorithm == "lr-pdh":
        fasra = FASRA(
            candidate_option_generator=candidate_generator,
            lr_pdh=lr_pdh
        )
    else:
        greedy_allocator = GreedyResourceAllocation(
            compute_capacity=edge_server.computation,
            bandwidth_capacity=edge_server.bandwidth,
        )
        fasra = GreedyFASRA(candidate_generator, greedy_allocator)

    # ========================================================
    # 8. RESOURCE ALLOCATION
    # ========================================================

    print("\n[8] Initializing resource allocator...")

    resource_allocator = ResourceAllocator(edge_server)

    # ========================================================
    # 9. INFERENCE EXECUTION
    # ========================================================

    print("\n[9] Initializing inference executor...")

    latency_calculator = LatencyCalculator()

    inference_executor = InferenceExecutor(
        latency_calculator
    )

    # ========================================================
    # 10. METRICS COLLECTION
    # ========================================================

    print("\n[10] Initializing metrics collector...")

    metrics_collector = MetricsCollector()

    # ========================================================
    # 11. SIMULATION CONTROLLER
    # ========================================================

    print("\n[11] Connecting simulation components...")

    simulation = SimulationController(
        edge_server=edge_server,
        service_classes=service_classes,
        request_generator=request_generator,
        candidate_option_generator=candidate_generator,
        resource_allocator=resource_allocator,
        inference_executor=inference_executor,
        metrics_collector=metrics_collector,
        fairness_manager=fairness_manager,
        fasra=fasra,
        epoch_manager=epoch_manager,
        cache_manager=cache_manager,
        cache_update_callback=cache_prediction_callback,
        cache_policy=cache_policy,
        verbose=not args.quiet
    )

    # ========================================================
    # 12. RUN SIMULATION
    # ========================================================

    # 500 slots is a quick integration run. The paper's full experiment
    # uses 10,000 slots (100 ms per slot, 20 slots per cache epoch).
    total_slots = args.slots

    print("\n" + "=" * 60)
    print("STARTING SIMULATION")
    print("Total slots:", total_slots)
    print("Random seed:", args.seed)
    print("Selection algorithm:", args.selection_algorithm)
    print("Allocation mode:", args.allocation_mode)
    print("Cache algorithm:", args.cache_algorithm)
    print("=" * 60)

    summary = simulation.run_simulation(total_slots)

    # ========================================================
    # 13. DISPLAY RESULTS
    # ========================================================

    print("\n" + "=" * 60)
    print("SIMULATION SUMMARY")
    print("=" * 60)

    print("\nTotal slots:", summary["total_slots"])
    print("Total profit:", summary["total_profit"])

    print("\nExecution statistics:")
    print(summary["execution_statistics"])

    print("\nFairness queues:")
    print(summary["fairness_queues"])

    print("\nMetrics:")
    print(summary["metrics"])

    print(
        "\nOptimization iterations:",
        len(summary["optimization_history"])
    )

    print("\nEpoch status:")
    print(epoch_manager.get_epoch_status())

    # ========================================================
    # 14. RESOURCE UTILIZATION VALIDATION
    # ========================================================

    metrics = simulation.metrics_collector

    assert len(metrics.compute_utilization) == total_slots
    assert len(metrics.bandwidth_utilization) == total_slots
    assert len(metrics.cache_utilization) == total_slots

    for values in [
        metrics.compute_utilization,
        metrics.bandwidth_utilization,
        metrics.cache_utilization
    ]:

        assert all(
            0.0 <= value <= 1.0
            for value in values
        )

    print("\nRESOURCE UTILIZATION VALIDATION PASSED!")

    # ========================================================
    # 15. REQUEST ACCOUNTING VALIDATION
    # ========================================================

    result_metrics = summary["metrics"]

    assert result_metrics["total_requests"] == (
        result_metrics["admitted_requests"]
        + result_metrics["rejected_requests"]
    )

    assert result_metrics["admitted_requests"] == (
        result_metrics["executed_requests"]
    )

    assert result_metrics["executed_requests"] == (
        result_metrics["successful_requests"]
        + result_metrics["execution_failures"]
    )

    print("REQUEST ACCOUNTING VALIDATION PASSED!")

    # ========================================================
    # 16. SIMULATION STATE VALIDATION
    # ========================================================

    assert summary["total_slots"] == total_slots

    assert len(simulation.simulation_results) == total_slots

    assert epoch_manager.current_slot == total_slots

    assert epoch_manager.current_epoch == total_slots // 20

    assert (
        edge_server.available_computation
        == edge_server.computation
    )

    assert (
        edge_server.available_bandwidth
        == edge_server.bandwidth
    )

    assert len(epoch_manager.last_selected_configurations) <= len(
        configurations
    )

    print("\nSIMULATION STATE VALIDATION PASSED!")

    print("\n" + "=" * 60)
    print("SIMULATION COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
