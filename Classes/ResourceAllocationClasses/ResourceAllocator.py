class ResourceAllocator:

    def __init__(self, edge_server):

        self.edge_server = edge_server

        self.compute_allocations = {}
        self.bandwidth_allocations = {}

    def check_feasibility(self, computation, bandwidth):

        return (
            computation <= self.edge_server.available_computation
            and bandwidth <= self.edge_server.available_bandwidth
        )

    def allocate_resources(self, request, computation, bandwidth):

        if not self.check_feasibility(computation, bandwidth):
            return False

        self.edge_server.available_computation -= computation
        self.edge_server.available_bandwidth -= bandwidth

        request.allocated_computation = computation
        request.allocated_bandwidth = bandwidth

        self.compute_allocations[request.request_id] = computation
        self.bandwidth_allocations[request.request_id] = bandwidth

        return True

    def release_resources(self, request):

        self.edge_server.available_computation += (
            request.allocated_computation
        )

        self.edge_server.available_bandwidth += (
            request.allocated_bandwidth
        )

        request.allocated_computation = 0
        request.allocated_bandwidth = 0