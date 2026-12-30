"""Thread-safe bounded LRU cache with optional monotonic TTL and telemetry."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class ThreadSafeLRUCache(Generic[K, V]):
    """O(1) thread-safe LRU cache backed by OrderedDict and an RLock."""

    def __init__(
        self,
        capacity: int = 1_024,
        *,
        ttl_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be a positive integer, got {capacity}")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError(f"ttl_seconds must be positive, got {ttl_seconds}")

        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self._store: OrderedDict[K, tuple[V, float | None]] = OrderedDict()

        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def get(self, key: K) -> V | None:
        """Return cached value and mark MRU, or None on miss/expiry."""
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None

            value, expires_at = entry
            if expires_at is not None and self._clock() >= expires_at:
                del self._store[key]
                self._misses += 1
                return None

            self._store.move_to_end(key)
            self._hits += 1
            return value

    def put(self, key: K, value: V) -> None:
        """Insert or refresh a key, evicting the least-recently-used entry if full."""
        expires_at = None if self.ttl_seconds is None else self._clock() + self.ttl_seconds
        with self._lock:
            if key in self._store:
                self._store[key] = (value, expires_at)
                self._store.move_to_end(key)
                return

            self._store[key] = (value, expires_at)
            if len(self._store) > self.capacity:
                self._store.popitem(last=False)
                self._evictions += 1

    def clear(self) -> None:
        """Evict all cached entries without resetting lifetime counters."""
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, int | float]:
        """Return cache telemetry for health endpoints and benchmarks."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total) if total > 0 else 0.0
            return {
                "size": len(self._store),
                "capacity": self.capacity,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": round(hit_rate, 4),
            }
