"""Thread-safe bounded LRU + TTL cache for Level-0 and Level-1 prefix states."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, overload

from clickround.grounding.types import FrameSnapshot


@dataclass
class FrameCacheStats:
    """Telemetry snapshot for ``LRUFramePrefixCache``."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    size: int = 0
    capacity: int = 0
    has_pinned_system_prefix: bool = False

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return float(self.hits / total) if total > 0 else 0.0


class LRUFramePrefixCache:
    """Thread-safe bounded LRU + TTL cache for per-frame visual prefix snapshots."""

    def __init__(
        self,
        capacity: int = 8,
        ttl_s: float = 5.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if ttl_s <= 0.0:
            raise ValueError(f"ttl_s must be > 0.0, got {ttl_s}")

        self._capacity = int(capacity)
        self._ttl_s = float(ttl_s)
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._entries: OrderedDict[int, tuple[FrameSnapshot, float]] = OrderedDict()
        self._pinned_system_prefix: Any = None
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def ttl_s(self) -> float:
        return self._ttl_s

    @property
    def pinned_system_prefix(self) -> Any:
        with self._lock:
            return self._pinned_system_prefix

    @pinned_system_prefix.setter
    def pinned_system_prefix(self, value: Any) -> None:
        with self._lock:
            self._pinned_system_prefix = value

    def pin_system_prefix(self, prefix_state: Any) -> None:
        """Store the immutable Level-0 system prefix KV/recurrent state."""
        self.pinned_system_prefix = prefix_state

    def clear_pinned_system_prefix(self) -> None:
        """Drop the pinned Level-0 system prefix state."""
        self.pinned_system_prefix = None

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    def _prune_expired_locked(self, now: float) -> int:
        expired_keys = [
            key
            for key, (_, stored_at) in self._entries.items()
            if (now - stored_at) >= self._ttl_s
        ]
        for key in expired_keys:
            del self._entries[key]
        self._expirations += len(expired_keys)
        return len(expired_keys)

    def get(self, frame_hash: int) -> FrameSnapshot | None:
        """Return the cached ``FrameSnapshot`` if present and unexpired, updating LRU order."""
        with self._lock:
            now = self._clock()
            item = self._entries.get(frame_hash)
            if item is None:
                self._misses += 1
                return None

            snapshot, stored_at = item
            if (now - stored_at) >= self._ttl_s:
                del self._entries[frame_hash]
                self._expirations += 1
                self._misses += 1
                return None

            self._entries.move_to_end(frame_hash)
            self._hits += 1
            return snapshot

    @overload
    def put(self, snapshot: FrameSnapshot) -> None: ...

    @overload
    def put(self, frame_hash: int, snapshot: FrameSnapshot) -> None: ...

    def put(
        self,
        snapshot_or_hash: FrameSnapshot | int,
        snapshot: FrameSnapshot | None = None,
    ) -> None:
        """Insert or refresh a ``FrameSnapshot`` entry, evicting LRU if at capacity."""
        if isinstance(snapshot_or_hash, FrameSnapshot) and snapshot is None:
            key = int(snapshot_or_hash.frame_hash)
            entry = snapshot_or_hash
        elif isinstance(snapshot_or_hash, int) and isinstance(snapshot, FrameSnapshot):
            key = int(snapshot_or_hash)
            entry = snapshot
        else:
            raise TypeError("Expected put(snapshot) or put(frame_hash, snapshot)")

        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)

            if key in self._entries:
                self._entries[key] = (entry, now)
                self._entries.move_to_end(key)
                return

            while len(self._entries) >= self._capacity:
                self._entries.popitem(last=False)
                self._evictions += 1

            self._entries[key] = (entry, now)

    def invalidate(self, frame_hash: int) -> bool:
        """Remove a specific frame snapshot if present."""
        with self._lock:
            return self._entries.pop(frame_hash, None) is not None

    def prune_expired(self) -> int:
        """Evict all entries older than ``ttl_s`` and return the count removed."""
        with self._lock:
            return self._prune_expired_locked(self._clock())

    def clear(self, include_pinned: bool = False) -> None:
        """Remove all frame entries and optionally clear ``pinned_system_prefix``."""
        with self._lock:
            self._entries.clear()
            if include_pinned:
                self._pinned_system_prefix = None

    def reset_stats(self) -> None:
        """Reset hit, miss, eviction, and expiration counters."""
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._evictions = 0
            self._expirations = 0

    def stats(self) -> FrameCacheStats:
        """Return a thread-safe snapshot of cache statistics."""
        with self._lock:
            self._prune_expired_locked(self._clock())
            return FrameCacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                size=len(self._entries),
                capacity=self._capacity,
                has_pinned_system_prefix=self._pinned_system_prefix is not None,
            )

    def __len__(self) -> int:
        with self._lock:
            self._prune_expired_locked(self._clock())
            return len(self._entries)

    def __contains__(self, frame_hash: object) -> bool:
        if not isinstance(frame_hash, int):
            return False
        with self._lock:
            item = self._entries.get(frame_hash)
            if item is None:
                return False
            _, stored_at = item
            if (self._clock() - stored_at) >= self._ttl_s:
                del self._entries[frame_hash]
                self._expirations += 1
                return False
            return True
