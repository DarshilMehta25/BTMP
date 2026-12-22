
from Classes.RequestAndCommunicationClasses.ServiceRequest import ServiceRequest
from Classes.SimulationClasses.InferenceExecutor import InferenceExecutor


class MockLatencyCalculator:

    def __init__(self, latency):
        self.latency = latency

    def calculate_latency(
        self, request, configuration,
        computation, bandwidth
    ):
        return self.latency


class MockConfiguration:
    pass


def create_accepted_request():

    request = ServiceRequest(
        request_id=1,
        service_class_id=1,
        minimum_accuracy=0.80,
        deadline=0.10,
        spectral_efficiency=2.0,
        local_inference_time=0.05,
        local_cost=100
    )

    request.mark_as_accepted(configuration_id=10)

    request.allocated_computation = 50
    request.allocated_bandwidth = 20

    return request


# Test 1: Successful execution
request1 = create_accepted_request()

executor1 = InferenceExecutor(
    MockLatencyCalculator(0.08)
)

result1 = executor1.execute_request(
    request1, MockConfiguration()
)

assert result1 is True
assert request1.is_completed is True
assert request1.is_failed is False
assert request1.actual_latency == 0.08


# Test 2: Deadline violation
request2 = create_accepted_request()

executor2 = InferenceExecutor(
    MockLatencyCalculator(0.15)
)

result2 = executor2.execute_request(
    request2, MockConfiguration()
)

assert result2 is False
assert request2.is_completed is False
assert request2.is_failed is True
assert request2.actual_latency == 0.15


# Test 3: Statistics
stats = executor2.get_execution_statistics()

assert stats["total_executed"] == 1
assert stats["completed"] == 0
assert stats["failed"] == 1

print("InferenceExecutor tests passed!")


# Test 4: A request deadline cannot override the 100 ms slot boundary.
request4 = create_accepted_request()
request4.deadline = 2.0
executor4 = InferenceExecutor(
    MockLatencyCalculator(1.01),
    slot_duration_units=1.0,
    seconds_per_latency_unit=0.1,
)
result4 = executor4.execute_request(request4, MockConfiguration())
assert result4 is False
assert request4.actual_latency == 1.01  # original latency is retained, not clipped
stats4 = executor4.get_execution_statistics()
assert stats4["slot_deadline_failures"] == 1
assert stats4["mean_completed_response_time_ms"] == 0.0

# Test 5: A request deadline remains independently binding when it is tighter.
request5 = create_accepted_request()
request5.deadline = 0.07
executor5 = InferenceExecutor(
    MockLatencyCalculator(0.08),
    slot_duration_units=1.0,
    seconds_per_latency_unit=0.1,
)
assert executor5.execute_request(request5, MockConfiguration()) is False
assert executor5.get_execution_statistics()["request_deadline_failures"] == 1

print("Slot-boundary and independent request-deadline tests passed!")
