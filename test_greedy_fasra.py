from types import SimpleNamespace

from Classes.ProposedOptimizationAlgorithmClasses.FASRA import GreedyFASRA


class Generator:
    def generate_options(self, requests):
        return [SimpleNamespace(request_id="r1", reward=3,
                                compute_allocation=2, bandwidth_allocation=2)]


class Allocator:
    def allocate(self, candidates):
        return list(candidates)


def test_greedy_fasra_adapter_returns_feasible_primal_without_fake_dual_bound():
    algorithm = GreedyFASRA(Generator(), Allocator())
    selected, lower, upper = algorithm.optimize([object()])
    assert len(selected) == 1
    assert lower == 3
    assert upper is None
