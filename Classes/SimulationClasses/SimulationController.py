class SimulationController:

    def __init__(self, edge_server, service_classes,
                 request_generator, cache_manager,
                 fairness_manager, fasra,
                 fptas_facc, epoch_manager):

        self.edge_server = edge_server
        self.service_classes = service_classes

        self.request_generator = request_generator
        self.cache_manager = cache_manager

        self.fairness_manager = fairness_manager

        self.fasra = fasra
        self.fptas_facc = fptas_facc

        self.epoch_manager = epoch_manager

        self.total_profit = 0

        self.simulation_results = []

    def run_simulation(self, total_slots):

        for slot in range(total_slots):

            if self.epoch_manager.is_new_epoch():

                self.update_cache()

            requests = self.request_generator.generate_requests(slot)

            self.process_requests(requests)

            self.record_results()

            self.epoch_manager.update_slot()

    def update_cache(self):

        pass

    def process_requests(self, requests):

        pass

    def record_results(self):

        pass