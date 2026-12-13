
class ResourceAllocator:

    def __init__(self, edge_server):
        self.edge_server = edge_server

        # Track allocations using request IDs
        self.compute_allocations = {}
        self.bandwidth_allocations = {}

    def check_feasibility(self, computation, bandwidth):
        """
        Check whether the requested resources are available.
        """

        if computation <= 0 or bandwidth <= 0:
            return False

        return (
            computation <= self.edge_server.available_computation
            and bandwidth <= self.edge_server.available_bandwidth
        )

    def allocate_resources(self, request, computation, bandwidth):
        """
        Allocate compute and bandwidth to a request.
        """

        request_id = request.request_id

        # Prevent duplicate allocation
        if request_id in self.compute_allocations:
            raise ValueError(
                f"Resources already allocated to request {request_id}"
            )

        if not self.check_feasibility(computation, bandwidth):
            return False

        # Deduct resources from edge server
        self.edge_server.available_computation -= computation
        self.edge_server.available_bandwidth -= bandwidth

        # Store allocation
        self.compute_allocations[request_id] = computation
        self.bandwidth_allocations[request_id] = bandwidth

        # Attach allocation details to request
        request.allocated_computation = computation
        request.allocated_bandwidth = bandwidth

        return True

    def release_resources(self, request):
        """
        Release resources allocated to a request.
        """

        request_id = request.request_id

        if request_id not in self.compute_allocations:
            return False

        computation = self.compute_allocations.pop(request_id)
        bandwidth = self.bandwidth_allocations.pop(request_id)

        self.edge_server.available_computation += computation
        self.edge_server.available_bandwidth += bandwidth

        request.allocated_computation = 0
        request.allocated_bandwidth = 0

        return True

    def get_allocation(self, request):
        """
        Get resources allocated to a particular request.
        """

        request_id = request.request_id

        return {
            "computation": self.compute_allocations.get(request_id, 0),
            "bandwidth": self.bandwidth_allocations.get(request_id, 0)
        }

    def reset(self):
        """
        Release all allocations and restore server resources.
        """

        self.compute_allocations.clear()
        self.bandwidth_allocations.clear()

        self.edge_server.reset_resources()
