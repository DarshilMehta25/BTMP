
from experiment_setup import create_experiment_setup

from Classes.FairnessClasses.FairnessManager import FairnessManager
from Classes.CacheManagementClasses.ConfigurationCache import ConfigurationCache
from Classes.CacheManagementClasses.FPTASFACC import FPTASFACC

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOptionGenerator import (
    CandidateOptionGenerator
)
from Classes.ProposedOptimizationAlgorithmClasses.LRPDH import LRPDH
from Classes.ProposedOptimizationAlgorithmClasses.FASRA import FASRA

from Classes.ResourceAllocationClasses.ResourceAllocator import ResourceAllocator

from Classes.RequestAndCommunicationClasses.ServiceRequest import ServiceRequest
from Classes.RequestAndCommunicationClasses.LatencyCalculator import LatencyCalculator

from Classes.SimulationClasses.InferenceExecutor import InferenceExecutor


def test_single_slot_integration():

    # 1. Initialize experiment
    setup = create_experiment_setup()

    edge_server = setup["edge_server"]
    service_classes = setup["service_classes"]
    configurations = setup["configurations"]

    # 2. Initialize fairness and cache
    fairness_manager = FairnessManager(service_classes)
    cache_manager = ConfigurationCache(edge_server)

    fptas = FPTASFACC(
        cache_capacity=edge_server.storage,
        epsilon=0.1,
        V=10,
        one_per_class=True,
    )

    predicted_profit = {
        c.configuration_id: 20.0 * c.accuracy for c in configurations
    }

    predicted_completions = {
        c.configuration_id: 6.0 * c.accuracy for c in configurations
    }

    selected_configs, _, _ = fptas.optimize(
        configurations,
        predicted_profit,
        predicted_completions,
        fairness_manager.get_all_queues()
    )

    cache_manager.apply_placement(selected_configs)

    cached_ids = [
        c.configuration_id
        for c in cache_manager.get_cached_configurations()
    ]

    assert cached_ids
    assert len(cached_ids) <= 5

    # 3. Create requests matching Class 1 (VGG16) and Class 2 (VGG19)
    class1_costs = {c.configuration_id: 3.0 for c in configurations if c.service_class_id == 1}
    class2_costs = {c.configuration_id: 3.2 for c in configurations if c.service_class_id == 2}
    requests = [
        ServiceRequest(
            request_id=1,
            service_class_id=1,
            minimum_accuracy=0.65,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.0,
            local_cost=10,
            device_costs=class1_costs,
            model_id="M_1",
            model_name="VGG16",
        ),
        ServiceRequest(
            request_id=2,
            service_class_id=2,
            minimum_accuracy=0.85,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.0,
            local_cost=12,
            device_costs=class2_costs,
            model_id="M_2",
            model_name="VGG19",
        ),
        ServiceRequest(
            request_id=3,
            service_class_id=1,
            minimum_accuracy=0.65,
            deadline=4.5,
            spectral_efficiency=2.0,
            local_inference_time=1.0,
            local_cost=10,
            device_costs=class1_costs,
            model_id="M_1",
            model_name="VGG16",
        ),
    ]

    # 4. Initialize candidate generator
    candidate_generator = CandidateOptionGenerator(
        edge_server=edge_server,
        fairness_manager=fairness_manager,
        control_parameter=10,
        allocation_levels=[
            (200, 40),
            (320, 70),
            (440, 100),
        ]
    )

    # 5. Initialize LR-PDH and FASRA
    lr_pdh = LRPDH(
        compute_capacity=edge_server.computation,
        bandwidth_capacity=edge_server.bandwidth,
        step_sizes=[0.1, 0.05, 0.01]
    )

    fasra = FASRA(
        candidate_option_generator=candidate_generator,
        lr_pdh=lr_pdh
    )

    selected_options, lower_bound, upper_bound = (
        fasra.optimize(requests)
    )

    candidate_options = fasra.get_candidate_options()

    assert candidate_options

    selected_request_ids = [
        option.request_id
        for option in selected_options
    ]

    assert len(selected_request_ids) == len(
        set(selected_request_ids)
    )

    # 6. Initialize resource allocator and executor
    resource_allocator = ResourceAllocator(edge_server)

    latency_calculator = LatencyCalculator()

    inference_executor = InferenceExecutor(
        latency_calculator
    )

    request_map = {
        request.request_id: request
        for request in requests
    }

    configuration_map = {
        config.configuration_id: config
        for config in configurations
    }

    # 7. Allocate and execute selected requests
    successful_requests = 0
    failed_requests = 0

    for option in selected_options:

        request = request_map[option.request_id]

        configuration = configuration_map[
            option.configuration_id
        ]

        allocated = resource_allocator.allocate_resources(
            request,
            option.compute_allocation,
            option.bandwidth_allocation
        )

        if not allocated:
            failed_requests += 1
            continue

        try:
            request.mark_as_accepted(
                option.configuration_id
            )

            success = inference_executor.execute_request(
                request,
                configuration
            )

            if success:
                successful_requests += 1
            else:
                failed_requests += 1

        finally:
            resource_allocator.release_resources(request)

    # 8. Update fairness queues
    arrivals = {}
    completions = {}

    for request in requests:

        class_id = request.service_class_id

        arrivals[class_id] = arrivals.get(class_id, 0) + 1

        if request.is_completed:
            completions[class_id] = (
                completions.get(class_id, 0) + 1
            )

    fairness_manager.update_all_queues(
        arrivals,
        completions
    )

    # 9. Validate resource restoration
    assert edge_server.available_computation == edge_server.computation
    assert edge_server.available_bandwidth == edge_server.bandwidth

    # 10. Validate execution accounting
    execution_stats = inference_executor.get_execution_statistics()

    assert (
        len(inference_executor.completed_requests)
        + len(inference_executor.failed_requests)
        == len(selected_options)
    )

    assert successful_requests == len(
        inference_executor.completed_requests
    )

    assert failed_requests == len(
        inference_executor.failed_requests
    )

    # 11. Validate selected options
    assert all(
        option.configuration_id in cached_ids
        for option in selected_options
    )

    assert lower_bound <= upper_bound + 1e-8

    print("\n========== SINGLE-SLOT RESULTS ==========")
    print("Candidate options:", len(candidate_options))
    print("Selected requests:", selected_request_ids)
    print("Successful:", successful_requests)
    print("Failed:", failed_requests)
    print("Execution statistics:", execution_stats)
    print("Fairness queues:", fairness_manager.get_all_queues())
    print("Lower bound:", lower_bound)
    print("Upper bound:", upper_bound)

    print("\nSINGLE-SLOT INTEGRATION TEST PASSED!")
