from types import SimpleNamespace
import pytest

from Classes.ProposedOptimizationAlgorithmClasses.GreedyResourceAllocation import (
    GreedyResourceAllocation,
)


def candidate(rid, reward, compute, bandwidth):
    return SimpleNamespace(
        request_id=rid, reward=reward,
        compute_allocation=compute, bandwidth_allocation=bandwidth,
    )


def test_greedy_enforces_both_capacities_and_one_option_per_request():
    allocator = GreedyResourceAllocation(10, 8)
    options = [
        candidate("a", 10, 6, 2),
        candidate("a", 9, 2, 2),
        candidate("b", 8, 4, 7),
        candidate("c", 7, 4, 4),
        candidate("d", -1, 1, 1),
    ]
    selected = allocator.allocate(options)
    assert [x.request_id for x in selected] == ["a", "c"]
    assert allocator.used_compute == 10
    assert allocator.used_bandwidth == 6


def test_greedy_resets_state_between_calls():
    allocator = GreedyResourceAllocation(5, 5)
    assert len(allocator.allocate([candidate("a", 1, 5, 5)])) == 1
    assert len(allocator.allocate([candidate("b", 1, 2, 2)])) == 1
    assert allocator.used_compute == 2
    assert allocator.used_bandwidth == 2


def test_greedy_rejects_invalid_reward_and_capacity():
    with pytest.raises(ValueError):
        GreedyResourceAllocation(0, 5)
    allocator = GreedyResourceAllocation(5, 5)
    with pytest.raises(ValueError):
        allocator.allocate([candidate("a", float("nan"), 1, 1)])
