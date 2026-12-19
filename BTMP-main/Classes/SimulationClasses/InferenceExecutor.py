
import numpy as np


class InferenceExecutor:

    def __init__(
        self,
        latency_calculator,
        runtime_overhead_mean=0.0,
        runtime_jitter_std=0.0,
        random_seed=None,
        slot_duration_units=1.0,
        seconds_per_latency_unit=0.1
    ):

        if runtime_overhead_mean < 0:
            raise ValueError("runtime_overhead_mean cannot be negative.")
        if runtime_jitter_std < 0:
            raise ValueError("runtime_jitter_std cannot be negative.")

        if slot_duration_units <= 0 or seconds_per_latency_unit <= 0:
            raise ValueError("Slot duration and latency-unit scale must be positive.")
        self.latency_calculator = latency_calculator
        # Latency equation uses normalized time units. One unit is calibrated
        # to one 100-ms simulation slot for this declared experiment.
        self.slot_duration_units = float(slot_duration_units)
        self.seconds_per_latency_unit = float(seconds_per_latency_unit)
        self.slot_deadline_failures = []
        self.request_deadline_failures = []
        self.runtime_overhead_mean = float(runtime_overhead_mean)
        self.runtime_jitter_std = float(runtime_jitter_std)
        self.rng = np.random.default_rng(random_seed)

        self.completed_requests = []
        self.failed_requests = []

    def execute_request(self, request, configuration):

        # Request must have accepted resources
        if not request.is_accepted:
            raise ValueError(
                "Cannot execute a request that has not been accepted."
            )

        if not hasattr(request, "allocated_computation"):
            raise ValueError(
                "Request has no computation allocation."
            )

        if not hasattr(request, "allocated_bandwidth"):
            raise ValueError(
                "Request has no bandwidth allocation."
            )

        # Calculate actual inference latency (with optional stochastic channel/runtime jitter)
        base_latency = self.latency_calculator.calculate_latency(
            request,
            configuration,
            request.allocated_computation,
            request.allocated_bandwidth
        )
        if self.runtime_jitter_std > 0.0 or self.runtime_overhead_mean > 0.0:
            jitter_factor = max(
                0.85,
                float(
                    self.rng.normal(
                        1.0 + self.runtime_overhead_mean,
                        self.runtime_jitter_std,
                    )
                ),
            )
            latency = base_latency * jitter_factor
        else:
            latency = base_latency

        # Both limits apply: a request must satisfy its own QoS deadline and
        # finish within the slot in which it was admitted. Latencies remain
        # in normalized units; do not clamp/cap the measured value.
        effective_deadline = min(float(request.deadline), self.slot_duration_units)
        if latency <= effective_deadline:

            request.mark_as_completed(latency)

            self.completed_requests.append(request)

            return True

        else:

            request.mark_as_failed(latency)

            self.failed_requests.append(request)
            if latency > self.slot_duration_units:
                self.slot_deadline_failures.append(request)
            if latency > float(request.deadline):
                self.request_deadline_failures.append(request)

            return False

    def get_execution_statistics(self):

        total = (
            len(self.completed_requests)
            + len(self.failed_requests)
        )

        success_rate = (
            len(self.completed_requests) / total
            if total > 0 else 0.0
        )

        return {
            "total_executed": total,
            "completed": len(self.completed_requests),
            "failed": len(self.failed_requests),
            "success_rate": success_rate,
            "slot_duration_units": self.slot_duration_units,
            "seconds_per_latency_unit": self.seconds_per_latency_unit,
            "slot_deadline_failures": len(self.slot_deadline_failures),
            "request_deadline_failures": len(self.request_deadline_failures),
            "mean_completed_response_time_ms": (
                float(np.mean([r.actual_latency for r in self.completed_requests]))
                * self.seconds_per_latency_unit * 1000.0
                if self.completed_requests else 0.0
            ),
            "p95_completed_response_time_ms": (
                float(np.percentile([r.actual_latency for r in self.completed_requests], 95))
                * self.seconds_per_latency_unit * 1000.0
                if self.completed_requests else 0.0
            )
        }
