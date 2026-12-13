
from experiment_setup import create_experiment_setup

from Classes.FairnessClasses.FairnessManager import FairnessManager

from Classes.CacheManagementClasses.ConfigurationCache import ConfigurationCache
from Classes.CacheManagementClasses.FPTASFACC import FPTASFACC

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOptionGenerator import CandidateOptionGenerator
from Classes.ProposedOptimizationAlgorithmClasses.LRPDH import LRPDH
from Classes.ProposedOptimizationAlgorithmClasses.FASRA import FASRA

from Classes.ResourceAllocationClasses.ResourceAllocator import ResourceAllocator

from Classes.RequestAndCommunicationClasses.RequestGenerator import RequestGenerator
from Classes.RequestAndCommunicationClasses.LatencyCalculator import LatencyCalculator

from Classes.SimulationClasses.InferenceExecutor import InferenceExecutor
from Classes.SimulationClasses.MetricsCollector import MetricsCollector
from Classes.SimulationClasses.EpochManager import EpochManager
from Classes.SimulationClasses.SimulationController import SimulationController


def test_multi_slot_integration():

    # ============================================================
    # 1. EXPERIMENT SETUP
    # ============================================================

    setup = create_experiment_setup()

    edge_server = setup["edge_server"]
    service_classes = setup["service_classes"]
    devices = setup["devices"]
    configurations = setup["configurations"]
    local_costs = setup["local_costs"]

    # ============================================================
    # 2. FAIRNESS MANAGER
    # ============================================================

    fairness_manager = FairnessManager(service_classes)

    # ============================================================
    # 3. CACHE MANAGEMENT
    # ============================================================

    cache_manager = ConfigurationCache(edge_server)

    fptas = FPTASFACC(
        cache_capacity=100,
        epsilon=0.1,
        V=10
    )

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
        return {
            "configurations": configurations,
            "predicted_profit": predicted_profit,
            "predicted_completions": predicted_completions
        }

    # ============================================================
    # 4. EPOCH MANAGER
    # ============================================================

    epoch_manager = EpochManager(
        epoch_length=20,
        fptas_optimizer=fptas,
        configuration_cache=cache_manager
    )

    # ============================================================
    # 5. REQUEST GENERATOR
    # ============================================================

    request_generator = RequestGenerator(
        service_classes=service_classes,
        devices=devices,

        arrival_rates={
            1: 2,
            2: 2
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

        local_costs=local_costs,

        random_seed=42
    )

    # ============================================================
    # 6. CANDIDATE OPTION GENERATOR
    # ============================================================

    candidate_generator = CandidateOptionGenerator(
        edge_server=edge_server,
        fairness_manager=fairness_manager,
        control_parameter=10,

        allocation_levels=[
            (20, 20),
            (30, 30),
            (40, 40)
        ]
    )

    # ============================================================
    # 7. LR-PDH OPTIMIZER AND FASRA
    # ============================================================

    lr_pdh_step_sizes = [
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

    lr_pdh = LRPDH(
        compute_capacity=edge_server.computation,
        bandwidth_capacity=edge_server.bandwidth,
        step_sizes=lr_pdh_step_sizes
    )

    fasra = FASRA(
        candidate_option_generator=candidate_generator,
        lr_pdh=lr_pdh
    )

    # ============================================================
    # 8. RESOURCE ALLOCATION
    # ============================================================

    resource_allocator = ResourceAllocator(edge_server)

    # ============================================================
    # 9. INFERENCE EXECUTION
    # ============================================================

    latency_calculator = LatencyCalculator()

    inference_executor = InferenceExecutor(
        latency_calculator
    )

    # ============================================================
    # 10. METRICS
    # ============================================================

    metrics_collector = MetricsCollector()

    # ============================================================
    # 11. SIMULATION CONTROLLER
    # ============================================================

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
        cache_update_callback=cache_prediction_callback
    )

    # ============================================================
    # 12. RUN SIMULATION
    # ============================================================

    print("\nSTARTING MULTI-SLOT SIMULATION")
    print("Simulation slots: 500")
    print("LR-PDH iterations per nonempty optimization call:",
          len(lr_pdh_step_sizes))

    summary = simulation.run_simulation(500)

    # ============================================================
    # 13. DISPLAY RESULTS
    # ============================================================

    print("\n========== SIMULATION SUMMARY ==========")

    print("Total slots:", summary["total_slots"])
    print("Total profit:", summary["total_profit"])

    print("Execution statistics:")
    print(summary["execution_statistics"])

    print("Fairness queues:")
    print(summary["fairness_queues"])

    print("Metrics:")
    print(summary["metrics"])

    print("Optimization calls:")
    print(len(summary["optimization_history"]))

    print("LR-PDH Diagnostics:")
    print(lr_pdh.get_diagnostics())

    print("PFR Diagnostics:")
    print(lr_pdh.pfr.get_diagnostics())

    print("Epoch status:")
    print(epoch_manager.get_epoch_status())

    # ============================================================
    # 14. VALIDATE RESOURCE UTILIZATION
    # ============================================================

    metrics_collector = simulation.metrics_collector

    assert len(metrics_collector.compute_utilization) == 500
    assert len(metrics_collector.bandwidth_utilization) == 500
    assert len(metrics_collector.cache_utilization) == 500

    for values in [
        metrics_collector.compute_utilization,
        metrics_collector.bandwidth_utilization,
        metrics_collector.cache_utilization
    ]:
        assert all(
            0.0 <= value <= 1.0
            for value in values
        )

    print("\nRESOURCE UTILIZATION VALIDATION PASSED!")

    # ============================================================
    # 15. VALIDATE REQUEST ACCOUNTING
    # ============================================================

    metrics = summary["metrics"]

    assert metrics["total_requests"] == (
        metrics["admitted_requests"]
        + metrics["rejected_requests"]
    )

    assert metrics["admitted_requests"] == (
        metrics["executed_requests"]
    )

    assert metrics["executed_requests"] == (
        metrics["successful_requests"]
        + metrics["execution_failures"]
    )

    print("REQUEST ACCOUNTING VALIDATION PASSED!")

    # ============================================================
    # 16. VALIDATE SIMULATION STATE
    # ============================================================

    assert summary["total_slots"] == 500

    assert len(simulation.simulation_results) == 500

    assert epoch_manager.current_slot == 500

    assert epoch_manager.current_epoch == 25

    assert edge_server.available_computation == edge_server.computation

    assert edge_server.available_bandwidth == edge_server.bandwidth

    assert len(epoch_manager.last_selected_configurations) <= 4

    print("\n500-SLOT INTEGRATION TEST PASSED!")
