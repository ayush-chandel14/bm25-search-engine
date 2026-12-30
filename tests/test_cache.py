from concurrent.futures import ThreadPoolExecutor

import pytest

from search_engine.cache import ThreadSafeLRUCache


def test_lru_validation() -> None:
    with pytest.raises(ValueError, match="capacity"):
        ThreadSafeLRUCache(capacity=0)
    with pytest.raises(ValueError, match="ttl_seconds"):
        ThreadSafeLRUCache(capacity=4, ttl_seconds=0.0)


def test_lru_eviction_order_and_refresh() -> None:
    cache: ThreadSafeLRUCache[str, int] = ThreadSafeLRUCache(capacity=2)
    cache.put("a", 1)
    cache.put("b", 2)

    # Touch 'a' so 'b' becomes least-recently-used.
    assert cache.get("a") == 1
    cache.put("c", 3)

    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3

    stats = cache.stats()
    assert stats["size"] == 2
    assert stats["hits"] == 3
    assert stats["misses"] == 1
    assert stats["evictions"] == 1
    assert stats["hit_rate"] == pytest.approx(0.75)


def test_lru_ttl_expiration_with_fake_clock() -> None:
    now = [100.0]
    cache: ThreadSafeLRUCache[str, str] = ThreadSafeLRUCache(
        capacity=4,
        ttl_seconds=10.0,
        clock=lambda: now[0],
    )
    cache.put("k1", "v1")
    assert cache.get("k1") == "v1"

    now[0] = 109.9
    assert cache.get("k1") == "v1"

    now[0] = 110.0
    assert cache.get("k1") is None
    assert len(cache) == 0


def test_lru_concurrent_access_is_thread_safe() -> None:
    cache: ThreadSafeLRUCache[int, int] = ThreadSafeLRUCache(capacity=32)

    def worker(worker_id: int) -> None:
        for i in range(200):
            key = (worker_id * 17 + i) % 64
            cache.put(key, key * 2)
            val = cache.get(key)
            if val is not None:
                assert val == key * 2

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))

    assert len(cache) <= 32
