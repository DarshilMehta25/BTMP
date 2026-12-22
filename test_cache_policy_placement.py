from types import SimpleNamespace

from Classes.BaselineModelClasses.LRUCacheBaseline import LRUCacheBaseline
from Classes.BaselineModelClasses.LFUCacheBaseline import LFUCacheBaseline


class Cache:
    capacity = 10


def cfg(cid, storage, class_id=1):
    return SimpleNamespace(configuration_id=cid, storage=storage, service_class_id=class_id)


def test_lru_placement_uses_recent_access_and_cold_start_is_deterministic():
    policy = LRUCacheBaseline(Cache())
    configs = [cfg("C1", 5, 1), cfg("C2", 5, 1), cfg("C3", 5, 2)]
    assert [x.configuration_id for x in policy.select_placement(configs)] == ["C1", "C3"]
    policy.record_access("C2")
    policy.record_access("C3")
    assert [x.configuration_id for x in policy.select_placement(configs)] == ["C3", "C2"]


def test_lfu_placement_uses_frequency_then_recency():
    policy = LFUCacheBaseline(Cache())
    configs = [cfg("C1", 5, 1), cfg("C2", 5, 1), cfg("C3", 5, 2)]
    policy.record_access("C1")
    policy.record_access("C2")
    policy.record_access("C2")
    selected = policy.select_placement(configs)
    assert [x.configuration_id for x in selected] == ["C2", "C1"]
