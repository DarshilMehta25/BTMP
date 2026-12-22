import argparse
import json
from pathlib import Path

from experiment_setup import create_experiment_setup

from Classes.FairnessClasses.FairnessManager import FairnessManager

from Classes.CacheManagementClasses.ConfigurationCache import ConfigurationCache
from Classes.CacheManagementClasses.CacheManager import CacheManager
from Classes.CacheManagementClasses.CacheReplacementCost import CacheReplacementCost
from Classes.CacheManagementClasses.FPTASFACC import FPTASFACC
from Classes.BaselineModelClasses.ProfitDrivenCachePolicy import (
    ProfitDrivenCachePolicy,
)
from Classes.BaselineModelClasses.DisCNN import (
    SRA,
    SUM,
    MUMS,
    DisCNNCachePolicy,
    DisCNNSelectionAdapter,
)
from Classes.BaselineModelClasses.AirMUA import (
    AirMUAAllocator,
    AirMUASelectionAdapter,
)
from Classes.BaselineModelClasses.IMPAC import (
    IMPACOptimizer,
    IMPACSelectionAdapter,
)
from Classes.BaselineModelClasses.RAPTOR import (
    RAPTOROptimizer,
    RAPTORSelectionAdapter,
)

from Classes.PredictionAndProfitClasses.DemandPredictor import DemandPredictor
from Classes.PredictionAndProfitClasses.CompletionProbabilityEstimator import (
    CompletionProbabilityEstimator,
)
from Classes.PredictionAndProfitClasses.ProfitEstimator import ProfitEstimator

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOptionGenerator import (
    CandidateOptionGenerator,
)
from Classes.ProposedOptimizationAlgorithmClasses.LRPDH import LRPDH
from Classes.ProposedOptimizationAlgorithmClasses.FASRA import FASRA

from Classes.ResourceAllocationClasses.ResourceAllocator import ResourceAllocator

from Classes.RequestAndCommunicationClasses.RequestGenerator import RequestGenerator
from Classes.RequestAndCommunicationClasses.LatencyCalculator import LatencyCalculator

from Classes.SimulationClasses.InferenceExecutor import InferenceExecutor
from Classes.SimulationClasses.MetricsCollector import MetricsCollector
from Classes.SimulationClasses.EpochManager import EpochManager
from Classes.SimulationClasses.SimulationController import SimulationController


DEFAULT_LR_STEP_SIZES = [
    0.10,
    0.08,
    0.06,
    0.05,
    0.04,
    0.03,
    0.02,
    0.015,
    0.01,
    0.008,
]
DEFAULT_COMPUTE_LEVELS = [200.0, 320.0, 440.0]
DEFAULT_BANDWIDTH_LEVELS = [40.0, 70.0, 100.0]


def build_simulation(args):
    """Construct an isolated simulation instance from parsed CLI arguments."""
    setup = create_experiment_setup(
        fairness_profile=args.fairness_profile,
        cache_capacity=args.cache_capacity,
        compute_capacity=args.compute_capacity,
        bandwidth_capacity=args.bandwidth_capacity,
    )

    edge_server = setup["edge_server"]
    service_classes = setup["service_classes"]
    devices = setup["devices"]
    configurations = setup["configurations"]
    local_costs = setup["local_costs"]
    accuracy_ranges = setup["accuracy_ranges"]
    deadline_ranges = setup["deadline_ranges"]
    spectral_efficiency_range = setup["spectral_efficiency_range"]
    device_costs = setup["device_costs"]

    epoch_length = 20
    arrival_rates = {
        sc.service_class_id: args.arrival_rate
        for sc in service_classes
    }

    fairness_manager = FairnessManager(service_classes)
    configuration_cache = ConfigurationCache(edge_server)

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

    demand_predictor = DemandPredictor(
        service_classes=service_classes,
        history_window=8,
    )

    compute_levels = [
        round(frac * edge_server.computation, 4)
        for frac in (0.25, 0.40, 0.55)
    ]
    bandwidth_levels = [
        round(frac * edge_server.bandwidth, 4)
        for frac in (0.20, 0.35, 0.50)
    ]

    if args.allocation_mode == "independent":
        allocation_levels = [
            (comp, bw)
            for comp in compute_levels
            for bw in bandwidth_levels
        ]
    else:
        allocation_levels = list(
            zip(compute_levels, bandwidth_levels)
        )

    if args.cache_algorithm == "profit-only":
        cache_policy = ProfitDrivenCachePolicy(edge_server.storage)
    elif args.cache_algorithm == "mums":
        mums_sra = SRA(
            compute_capacity=edge_server.computation,
            bandwidth_capacity=edge_server.bandwidth,
            compute_cost=edge_server.compute_cost,
            bandwidth_cost=edge_server.bandwidth_cost,
            allocation_levels=allocation_levels,
        )
        mums_sum = SUM(mums_sra)
        mums_optimizer = MUMS(mums_sum, cache_capacity=edge_server.storage)
        cache_policy = DisCNNCachePolicy(
            mums=mums_optimizer,
            service_classes=service_classes,
            devices=devices,
            local_costs=local_costs,
            device_costs=device_costs,
            accuracy_ranges=accuracy_ranges,
            deadline_ranges=deadline_ranges,
            spectral_efficiency_range=spectral_efficiency_range,
            arrival_rates=arrival_rates,
            demand_predictor=demand_predictor,
            epoch_length=epoch_length,
        )
    else:
        cache_policy = None

    fptas = FPTASFACC(
        cache_capacity=edge_server.storage,
        epsilon=args.epsilon,
        V=args.V,
        one_per_class=True,
    )
    completion_estimator = CompletionProbabilityEstimator(
        alpha_prior=9.0,
        beta_prior=1.0,
    )
    profit_estimator = ProfitEstimator(edge_server)

    # Prior expected net profit per configuration based on device reservation
    # prices and midpoint resource operating cost.
    default_avg_cost = profit_estimator.calculate_operating_cost(
        sum(compute_levels) / len(compute_levels),
        sum(bandwidth_levels) / len(bandwidth_levels),
    )
    initial_net_profit = {}
    for cfg in configurations:
        res_prices = [
            max(0.0, local_costs[dev.device_id] - device_costs[dev.device_id][cfg.configuration_id])
            for dev in devices
            if dev.service_class_id == cfg.service_class_id
            and cfg.configuration_id in device_costs.get(dev.device_id, {})
        ]
        avg_res_price = sum(res_prices) / len(res_prices) if res_prices else 2.0
        initial_net_profit[cfg.configuration_id] = max(0.5, avg_res_price - default_avg_cost)

    epoch_manager = EpochManager(
        epoch_length=epoch_length,
        fptas_optimizer=fptas,
        configuration_cache=cache_manager,
    )

    request_generator = RequestGenerator(
        service_classes=service_classes,
        devices=devices,
        arrival_rates=arrival_rates,
        accuracy_ranges=accuracy_ranges,
        deadline_ranges=deadline_ranges,
        spectral_efficiency_range=spectral_efficiency_range,
        device_costs=device_costs,
        random_seed=args.seed,
        local_costs=local_costs,
        epoch_length=epoch_length,
        demand_wave_amplitude=args.demand_wave_amplitude,
        demand_wave_period_epochs=15,
    )

    lr_pdh = None
    candidate_generator = None

    if args.selection_algorithm == "lr-pdh":
        candidate_generator_kwargs = {
            "edge_server": edge_server,
            "fairness_manager": fairness_manager,
            "control_parameter": args.V,
            "include_fairness_queue": True,
        }
        if args.allocation_mode == "independent":
            candidate_generator_kwargs.update(
                compute_levels=compute_levels,
                bandwidth_levels=bandwidth_levels,
            )
        else:
            candidate_generator_kwargs["allocation_levels"] = allocation_levels
        candidate_generator = CandidateOptionGenerator(**candidate_generator_kwargs)
        lr_pdh = LRPDH(
            compute_capacity=edge_server.computation,
            bandwidth_capacity=edge_server.bandwidth,
            step_sizes=DEFAULT_LR_STEP_SIZES,
            max_iterations=args.lr_iterations,
        )
        fasra = FASRA(
            candidate_option_generator=candidate_generator,
            lr_pdh=lr_pdh,
        )
    elif args.selection_algorithm == "discnn":
        discnn_sra = SRA(
            compute_capacity=edge_server.computation,
            bandwidth_capacity=edge_server.bandwidth,
            compute_cost=edge_server.compute_cost,
            bandwidth_cost=edge_server.bandwidth_cost,
            allocation_levels=allocation_levels,
        )
        discnn_sum = SUM(discnn_sra)
        fasra = DisCNNSelectionAdapter(edge_server=edge_server, sum_optimizer=discnn_sum)
    elif args.selection_algorithm == "airmua":
        airmua_allocator = AirMUAAllocator(
            compute_capacity=edge_server.computation,
            bandwidth_capacity=edge_server.bandwidth,
        )
        fasra = AirMUASelectionAdapter(
            edge_server=edge_server,
            airmua_allocator=airmua_allocator,
            allocation_levels=allocation_levels,
        )
    elif args.selection_algorithm == "impac":
        impac_optimizer = IMPACOptimizer(
            edge_server=edge_server,
            allocation_levels=allocation_levels,
            delay_target=4.5,
            random_seed=args.seed,
        )
        fasra = IMPACSelectionAdapter(impac_optimizer)
    else:
        raptor_optimizer = RAPTOROptimizer(
            edge_server=edge_server,
            allocation_levels=allocation_levels,
        )
        fasra = RAPTORSelectionAdapter(raptor_optimizer)

    resource_allocator = ResourceAllocator(edge_server)
    latency_calculator = LatencyCalculator()
    inference_executor = InferenceExecutor(
        latency_calculator,
        runtime_overhead_mean=args.runtime_overhead_mean,
        runtime_jitter_std=args.runtime_jitter_std,
        random_seed=args.seed + 1000,
        slot_duration_units=6.0,
        seconds_per_latency_unit=1.0,
    )
    metrics_collector = MetricsCollector()

    predictor_state = {
        "last_epoch": -1,
        "slot_cursor": 0,
        "completed_cursor": 0,
        "failed_cursor": 0,
        "net_profit_ema": dict(initial_net_profit),
        "cached_prediction": None,
    }

    def cache_prediction_callback(current_epoch):
        # Idempotent within an epoch (e.g. LRU/LFU configuration lookup).
        if (
            predictor_state["cached_prediction"] is not None
            and current_epoch == predictor_state["last_epoch"]
        ):
            return predictor_state["cached_prediction"]

        if current_epoch > 0:
            new_slots = metrics_collector.class_arrival_history[
                predictor_state["slot_cursor"]:
            ]
            if new_slots:
                epoch_arrivals = {
                    sc.service_class_id: 0 for sc in service_classes
                }
                for slot_map in new_slots:
                    for cid, count in slot_map.items():
                        epoch_arrivals[cid] = epoch_arrivals.get(cid, 0) + count
                for cid, total in epoch_arrivals.items():
                    demand_predictor.record_arrivals(cid, total)
                predictor_state["slot_cursor"] += len(new_slots)

            new_completed = inference_executor.completed_requests[
                predictor_state["completed_cursor"]:
            ]
            for req in new_completed:
                cfg_id = req.selected_configuration_id
                completion_estimator.record_result(cfg_id, True)
                op_cost = profit_estimator.calculate_operating_cost(
                    req.allocated_computation, req.allocated_bandwidth
                )
                realized_net = req.get_reservation_price(cfg_id) - op_cost
                prev = predictor_state["net_profit_ema"].get(cfg_id, realized_net)
                predictor_state["net_profit_ema"][cfg_id] = 0.75 * prev + 0.25 * realized_net
            predictor_state["completed_cursor"] += len(new_completed)

            new_failed = inference_executor.failed_requests[
                predictor_state["failed_cursor"]:
            ]
            for req in new_failed:
                completion_estimator.record_result(req.selected_configuration_id, False)
            predictor_state["failed_cursor"] += len(new_failed)

        predicted_profit = {}
        predicted_completions = {}
        for cfg in configurations:
            cid = cfg.service_class_id
            if current_epoch == 0 or cid not in demand_predictor.arrival_history:
                expected_arrivals = arrival_rates[cid] * epoch_length
            else:
                expected_arrivals = demand_predictor.predict_class_demand(cid)

            acc_min, acc_max = accuracy_ranges[cid]
            coverage = min(
                1.0, max(0.0, (cfg.accuracy - acc_min) / (acc_max - acc_min))
            )
            p_complete = completion_estimator.calculate_probability(cfg.configuration_id)
            expected_comp = max(0.05, expected_arrivals * coverage * p_complete)
            unit_profit = profit_estimator.estimate_profit(
                cfg.configuration_id,
                predictor_state["net_profit_ema"][cfg.configuration_id],
                0.0,
            )
            predicted_completions[cfg.configuration_id] = expected_comp
            predicted_profit[cfg.configuration_id] = expected_comp * unit_profit

        installation_costs, eviction_costs = (
            replacement_cost_model.calculate_configuration_costs(configurations)
        )
        payload = {
            "configurations": configurations,
            "predicted_profit": predicted_profit,
            "predicted_completions": predicted_completions,
            "installation_costs": installation_costs,
            "eviction_costs": eviction_costs,
        }
        predictor_state["last_epoch"] = current_epoch
        predictor_state["cached_prediction"] = payload
        return payload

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
        verbose=not args.quiet,
    )

    return {
        "simulation": simulation,
        "edge_server": edge_server,
        "service_classes": service_classes,
        "devices": devices,
        "configurations": configurations,
        "epoch_manager": epoch_manager,
        "lr_pdh": lr_pdh,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Fairness-aware 5-class edge simulation")
    parser.add_argument(
        "--slots",
        type=int,
        default=10000,
        help="Number of simulation slots (default: paper horizon 10000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for request generation and runtime execution",
    )
    parser.add_argument(
        "--selection-algorithm",
        choices=("lr-pdh", "discnn", "airmua", "impac", "raptor"),
        default="lr-pdh",
        help="Fast-timescale selector; discnn/airmua/impac/raptor are literature baselines",
    )
    parser.add_argument(
        "--allocation-mode",
        choices=("independent", "paired"),
        default="independent",
        help="Cartesian compute/bandwidth grid (GF=3, GW=3) or paired levels",
    )
    parser.add_argument(
        "--cache-algorithm",
        choices=("fptas", "mums", "profit-only"),
        default="fptas",
        help="Epoch-level cache placement algorithm",
    )
    parser.add_argument(
        "--fairness-profile",
        choices=("equal", "heterogeneous"),
        default="equal",
        help="Five-class fairness target profile q_k",
    )
    parser.add_argument(
        "--arrival-rate",
        type=float,
        default=0.10,
        help="Mean Poisson arrival rate per service class per slot (default: 0.10)",
    )
    parser.add_argument(
        "--cache-capacity",
        type=float,
        default=500.0,
        help="Edge server cache storage capacity S in MB (default: 500.0)",
    )
    parser.add_argument(
        "--compute-capacity",
        type=float,
        default=800.0,
        help="Edge server compute capacity F in GFLOPS (default: 800.0)",
    )
    parser.add_argument(
        "--bandwidth-capacity",
        type=float,
        default=200.0,
        help="Edge server bandwidth capacity W in MHz (default: 200.0)",
    )
    parser.add_argument(
        "--V",
        type=float,
        default=10.0,
        help="Lyapunov control parameter V (default: 10.0)",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.1,
        help="FPTAS approximation parameter epsilon in (0, 1) (default: 0.1)",
    )
    parser.add_argument(
        "--lr-iterations",
        type=int,
        default=10,
        help="Maximum LR-PDH iterations R (1-10, default: 10)",
    )
    parser.add_argument(
        "--demand-wave-amplitude",
        type=float,
        default=0.40,
        help="Epoch-level sinusoidal demand modulation amplitude in [0, 1) (default: 0.40)",
    )
    parser.add_argument(
        "--runtime-overhead-mean",
        type=float,
        default=0.03,
        help="Mean relative runtime latency overhead fraction (default: 0.03)",
    )
    parser.add_argument(
        "--runtime-jitter-std",
        type=float,
        default=0.08,
        help="Standard deviation of relative runtime latency jitter (default: 0.08)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write machine-readable simulation summary JSON",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-slot progress output",
    )
    args = parser.parse_args()
    if args.slots <= 0:
        parser.error("--slots must be a positive integer")
    if args.arrival_rate < 0:
        parser.error("--arrival-rate must be nonnegative")
    if not 1 <= args.lr_iterations <= 20:
        parser.error("--lr-iterations must be between 1 and 20")
    return args


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("FAIRNESS-AWARE EDGE SIMULATION (5-CLASS)")
    print("=" * 60)
    print("\n[1] Initializing experiment setup...")

    components = build_simulation(args)
    simulation = components["simulation"]
    edge_server = components["edge_server"]
    service_classes = components["service_classes"]
    devices = components["devices"]
    configurations = components["configurations"]
    epoch_manager = components["epoch_manager"]
    lr_pdh = components["lr_pdh"]

    print("Service classes:", len(service_classes))
    print("End devices:", len(devices))
    print("DNN configurations:", len(configurations))
    print("Fairness profile:", args.fairness_profile)

    total_slots = args.slots

    print("\n" + "=" * 60)
    print("STARTING SIMULATION")
    print("Total slots:", total_slots)
    print("Random seed:", args.seed)
    print("Selection algorithm:", args.selection_algorithm)
    print("Allocation mode:", args.allocation_mode)
    print("Cache algorithm:", args.cache_algorithm)
    print("V:", args.V, "| epsilon:", args.epsilon, "| R:", args.lr_iterations)
    print("=" * 60)

    summary = simulation.run_simulation(total_slots)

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
    print("\nOptimization iterations:", len(summary["optimization_history"]))
    print("\nLR-PDH diagnostics:")
    print(lr_pdh.get_diagnostics() if lr_pdh is not None else "N/A (baseline selector)")
    print("\nEpoch status:")
    print(epoch_manager.get_epoch_status())

    metrics = simulation.metrics_collector
    assert len(metrics.compute_utilization) == total_slots
    assert len(metrics.bandwidth_utilization) == total_slots
    assert len(metrics.cache_utilization) == total_slots
    for values in (
        metrics.compute_utilization,
        metrics.bandwidth_utilization,
        metrics.cache_utilization,
    ):
        assert all(0.0 <= value <= 1.0 for value in values)
    print("\nRESOURCE UTILIZATION VALIDATION PASSED!")

    result_metrics = summary["metrics"]
    assert result_metrics["total_requests"] == (
        result_metrics["admitted_requests"] + result_metrics["rejected_requests"]
    )
    assert result_metrics["admitted_requests"] == result_metrics["executed_requests"]
    assert result_metrics["executed_requests"] == (
        result_metrics["successful_requests"] + result_metrics["execution_failures"]
    )
    print("REQUEST ACCOUNTING VALIDATION PASSED!")

    assert summary["total_slots"] == total_slots
    assert len(simulation.simulation_results) == total_slots
    assert epoch_manager.current_slot == total_slots
    assert epoch_manager.current_epoch == total_slots // 20
    assert edge_server.available_computation == edge_server.computation
    assert edge_server.available_bandwidth == edge_server.bandwidth
    assert len(epoch_manager.last_selected_configurations) <= len(service_classes)
    cached_classes = [c.service_class_id for c in epoch_manager.last_selected_configurations]
    assert len(cached_classes) == len(set(cached_classes))
    print("\nSIMULATION STATE VALIDATION PASSED!")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "experiment": f"{args.cache_algorithm.upper()} + {args.selection_algorithm.upper()}",
            "slots": total_slots,
            "seed": args.seed,
            "fairness_profile": args.fairness_profile,
            "arrival_rate_per_class": args.arrival_rate,
            "cache_capacity": args.cache_capacity,
            "compute_capacity": args.compute_capacity,
            "bandwidth_capacity": args.bandwidth_capacity,
            "V": args.V,
            "epsilon": args.epsilon,
            "lr_iterations": args.lr_iterations,
            "allocation_mode": args.allocation_mode,
            "total_profit": summary["total_profit"],
            "average_profit_per_slot": summary["total_profit"] / total_slots,
            "metrics": result_metrics,
            "lr_pdh_diagnostics": lr_pdh.get_diagnostics() if lr_pdh is not None else None,
            "final_fairness_queues": summary["fairness_queues"],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote JSON summary to {out_path}")

    print("\n" + "=" * 60)
    print("SIMULATION COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
