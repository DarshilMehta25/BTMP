from types import SimpleNamespace

from Classes.BaselineModelClasses.LRUCacheBaseline import LRUCacheBaseline
from Classes.BaselineModelClasses.LFUCacheBaseline import LFUCacheBaseline
from Classes.BaselineModelClasses.ProfitOnlySelection import ProfitOnlySelection


class FakeCache:
    capacity = 10

    def __init__(self):
        self.items = {}

    def get_cached_configurations(self):
        return list(self.items.values())

    def contains(self, key):
        return key in self.items

    def get_available_storage(self):
        return self.capacity - sum(x.storage for x in self.items.values())

    def add_configuration(self, config):
        if config.storage > self.get_available_storage():
            return False
        self.items[config.configuration_id] = config
        return True

    def remove_configuration(self, key):
        return self.items.pop(key, None) is not None

    def get_cache_status(self):
        return {"configuration_ids": sorted(self.items)}


def cfg(key, storage=6):
    return SimpleNamespace(configuration_id=key, storage=storage)


def test_lru_evicts_least_recently_used():
    cache = FakeCache()
    policy = LRUCacheBaseline(cache)
    policy.update_cache([cfg("a")])
    policy.record_access("a", 10)
    policy.update_cache([cfg("b")])
    assert set(cache.items) == {"b"}


def test_lfu_evicts_least_frequently_used():
    cache = FakeCache()
    policy = LFUCacheBaseline(cache)
    policy.update_cache([cfg("a")])
    policy.record_access("a")
    policy.record_access("a")
    policy.update_cache([cfg("b")])
    assert set(cache.items) == {"b"}


def test_profit_only_selects_best_positive_option_per_request():
    request_a = SimpleNamespace(request_id="a", reservation_price=10)
    request_b = SimpleNamespace(request_id="b", reservation_price=1)
    def candidate(request, cost):
        return SimpleNamespace(request=request,
                               allocation_option=SimpleNamespace(computation=cost, bandwidth=0))
    selector = ProfitOnlySelection(1)
    chosen = selector.select_requests([
        candidate(request_a, 2), candidate(request_a, 1), candidate(request_b, 2)
    ])
    assert len(chosen) == 1
    assert chosen[0].request.request_id == "a"
    assert chosen[0].allocation_option.computation == 1
