
from math import isfinite


class LatencyCalculator:
    """
    Calculates collaborative inference latency.

    Paper equation:
    T_iv = T_loc + d_kv/f_i + o_kv/(eta_i*w_i) + T_oh
    """

    @staticmethod
    def calculate_latency(
        request,
        configuration,
        compute_allocation,
        bandwidth_allocation,
        overhead=0.0
    ):

        values = {
            "Compute allocation": compute_allocation,
            "Bandwidth allocation": bandwidth_allocation,
            "Spectral efficiency": request.spectral_efficiency,
            "Overhead": overhead,
            "Local inference time": request.local_inference_time,
            "Configuration computation": configuration.computation,
            "Feature map size": configuration.feature_map_size
        }

        for name, value in values.items():
            if not isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if compute_allocation <= 0:
            raise ValueError("Compute allocation must be positive.")

        if bandwidth_allocation <= 0:
            raise ValueError("Bandwidth allocation must be positive.")

        if request.spectral_efficiency <= 0:
            raise ValueError("Spectral efficiency must be positive.")

        if overhead < 0:
            raise ValueError("Overhead cannot be negative.")

        if (
            request.local_inference_time < 0
            or configuration.computation < 0
            or configuration.feature_map_size < 0
        ):
            raise ValueError("Latency components cannot be negative.")

        local_time = request.local_inference_time

        edge_inference_time = (
            configuration.computation / compute_allocation
        )

        transmission_time = (
            configuration.feature_map_size
            / (
                request.spectral_efficiency
                * bandwidth_allocation
            )
        )

        total_latency = (
            local_time
            + edge_inference_time
            + transmission_time
            + overhead
        )

        if not isfinite(total_latency):
            raise ValueError("Calculated latency is not finite.")

        return total_latency

    @staticmethod
    def meets_deadline(
        request,
        configuration,
        compute_allocation,
        bandwidth_allocation,
        overhead=0.0
    ):

        latency = LatencyCalculator.calculate_latency(
            request,
            configuration,
            compute_allocation,
            bandwidth_allocation,
            overhead
        )

        return latency <= request.deadline
