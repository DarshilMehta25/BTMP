
from experiment_setup import create_experiment_setup

from Classes.FairnessClasses.FairnessManager import FairnessManager
from Classes.CacheManagementClasses.ConfigurationCache import ConfigurationCache
from Classes.CacheManagementClasses.FPTASFACC import FPTASFACC

from Classes.ProposedOptimizationAlgorithmClasses.CandidateOptionGenerator import (
    CandidateOptionGenerator
)
from Classes.ProposedOptimizationAlgorithmClasses.LRPDH import LRPDH
from Classes.ProposedOptimizationAlgorithmClasses.FASRA import FASRA

from Classes.RequestAndCommunicationClasses.ServiceRequest import (
    ServiceRequest
)


def test_fasra_integration():

    # 1. Create experiment
    setup = create_experiment_setup()

    edge_server = setup["edge_server"]
    service_classes = setup["service_classes"]
    configurations = setup["configurations"]

    # 2. Fairness manager
    fairness_manager = FairnessManager(service_classes)

    # 3. Cache and FPTAS-FACC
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

    assert len(cached_ids) > 0
    assert len(cached_ids) <= 5

    # 4. Create requests demanding Class 1 (VGG16) and Class 2 (VGG19)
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

    # 5. Candidate generator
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

    # 6. LR-PDH optimizer
    lr_pdh = LRPDH(
        compute_capacity=edge_server.computation,
        bandwidth_capacity=edge_server.bandwidth,
        step_sizes=[0.1, 0.05, 0.01]
    )

    # 7. Initialize and execute FASRA
    fasra = FASRA(
        candidate_option_generator=candidate_generator,
        lr_pdh=lr_pdh
    )

    selected_options, lower_bound, upper_bound = (
        fasra.optimize(requests)
    )

    # 8. Validate candidate generation
    candidate_options = fasra.get_candidate_options()

    assert len(candidate_options) > 0

    # 9. Validate selected requests
    selected_request_ids = [
        option.request_id
        for option in selected_options
    ]

    assert len(selected_request_ids) == len(
        set(selected_request_ids)
    )

    # 10. Validate resource constraints
    compute_used = sum(
        option.compute_allocation
        for option in selected_options
    )

    bandwidth_used = sum(
        option.bandwidth_allocation
        for option in selected_options
    )

    assert compute_used <= edge_server.computation
    assert bandwidth_used <= edge_server.bandwidth

    # 11. Validate cache eligibility
    assert all(
        option.configuration_id in cached_ids
        for option in selected_options
    )

    # 12. Validate optimization bounds
    assert lower_bound >= 0
    assert upper_bound >= 0
    assert lower_bound <= upper_bound + 1e-8

    # 13. Validate FASRA result accessors
    assert fasra.get_selected_options() == selected_options
    assert fasra.get_selected_requests() == [
        option.request for option in selected_options
    ]

    print("\n========== FASRA TEST RESULTS ==========")
    print("Candidate options:", len(candidate_options))
    print("Selected requests:", selected_request_ids)
    print("Compute used:", compute_used)
    print("Bandwidth used:", bandwidth_used)
    print("Lower bound:", lower_bound)
    print("Upper bound:", upper_bound)
    print("\nFASRA integration test PASSED!")
