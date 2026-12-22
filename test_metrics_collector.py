from Classes.SimulationClasses.MetricsCollector import MetricsCollector


def test_metrics_collector():
    metrics = MetricsCollector()

    # Request accounting: three arrivals, two admitted, one rejected.
    metrics.record_arrival()
    metrics.record_arrival()
    metrics.record_arrival()

    metrics.record_admission()
    metrics.record_admission()
    metrics.record_rejection()

    assert metrics.total_requests == 3
    assert metrics.admitted_requests == 2
    assert metrics.rejected_requests == 1
    assert abs(metrics.calculate_admission_ratio() - 2 / 3) < 1e-9

    # Execution accounting applies only to requests that were executed.
    metrics.record_execution(True)
    metrics.record_execution(False)

    assert metrics.executed_requests == 2
    assert metrics.successful_requests == 1
    assert metrics.execution_failures == 1
    assert abs(metrics.calculate_execution_success_ratio() - 0.5) < 1e-9
    assert abs(metrics.calculate_success_ratio() - 1 / 3) < 1e-9

    # Profit metrics.
    metrics.record_profit(100)
    metrics.record_profit(200)

    assert metrics.total_profit == 300
    assert metrics.calculate_average_profit() == 150

    # Per-epoch timing metrics.
    metrics.record_epoch_timing(0.002, [1.0, 2.0])
    metrics.record_epoch_timing(0.004, [1.5])
    assert abs(metrics.calculate_mean_epoch_algorithm_runtime_ms() - 3.0) < 1e-9
    assert abs(metrics.calculate_mean_epoch_service_time_s() - 1.5) < 1e-9

    # Per-slot timing is independent of the retained epoch-level measurements.
    metrics.record_slot_timing(0.001, [0.5, 1.5])
    metrics.record_slot_timing(0.003, [2.0])
    assert abs(metrics.calculate_mean_slot_algorithm_runtime_ms() - 2.0) < 1e-9
    assert abs(metrics.calculate_mean_slot_service_time_s() - 1.5) < 1e-9

    summary = metrics.get_summary()

    assert summary["total_requests"] == 3
    assert summary["admitted_requests"] == 2
    assert summary["rejected_requests"] == 1
    assert summary["executed_requests"] == 2
    assert summary["successful_requests"] == 1
    assert summary["execution_failures"] == 1
    assert summary["total_profit"] == 300
    assert abs(summary["mean_epoch_algorithm_runtime_ms"] - 3.0) < 1e-9
    assert abs(summary["mean_epoch_service_time_s"] - 1.5) < 1e-9
    assert abs(summary["mean_slot_algorithm_runtime_ms"] - 2.0) < 1e-9
    assert abs(summary["mean_slot_service_time_s"] - 1.5) < 1e-9

    print("MetricsCollector tests passed!")


if __name__ == "__main__":
    test_metrics_collector()
