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

    # Latency metrics.
    metrics.record_latency(10)
    metrics.record_latency(20)

    assert metrics.calculate_average_latency() == 15

    summary = metrics.get_summary()

    assert summary["total_requests"] == 3
    assert summary["admitted_requests"] == 2
    assert summary["rejected_requests"] == 1
    assert summary["executed_requests"] == 2
    assert summary["successful_requests"] == 1
    assert summary["execution_failures"] == 1
    assert summary["total_profit"] == 300
    assert summary["average_latency"] == 15

    print("MetricsCollector tests passed!")


if __name__ == "__main__":
    test_metrics_collector()
