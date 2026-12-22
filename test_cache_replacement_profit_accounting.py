from Classes.SimulationClasses.SimulationController import SimulationController


class FakeEpochManager:
    current_epoch = 0
    last_cache_transition = {"replacement_cost": 12.5}

    def optimize_cache_placement(self, **kwargs):
        return [], 0.0, 0


class FakeFairnessManager:
    def get_all_queues(self):
        return {1: 0.0}


class FakeMetricsCollector:
    def __init__(self):
        self.cache_costs = []

    def record_cache_replacement_cost(self, cost):
        self.cache_costs.append(cost)


def test_cache_replacement_cost_is_deducted_from_total_profit():
    controller = SimulationController.__new__(SimulationController)
    controller.cache_update_callback = lambda epoch: {
        "configurations": [],
        "predicted_profit": {},
        "predicted_completions": {},
    }
    controller.epoch_manager = FakeEpochManager()
    controller.fairness_manager = FakeFairnessManager()
    controller.metrics_collector = FakeMetricsCollector()
    controller.total_profit = 100.0

    controller.update_cache()

    assert controller.total_profit == 87.5
    assert controller.metrics_collector.cache_costs == [12.5]
