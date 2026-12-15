"""Per-turn latency telemetry and rolling percentile summaries."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(slots=True)
class TurnTelemetry:
    """Latency breakdown and hit flags for a single text or voice turn."""

    instruction: str
    path: str
    grounding_ms: float = 0.0
    ax_safety_ms: float = 0.0
    dispatch_ms: float = 0.0
    post_eou_ms: float = 0.0
    total_ms: float = 0.0
    cache_hit: bool = False
    speculative_hit: bool = False
    aborted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50": float(np.percentile(arr, 50.0)),
        "p95": float(np.percentile(arr, 95.0)),
        "p99": float(np.percentile(arr, 99.0)),
    }


class TelemetryTracker:
    """Bounded rolling tracker for per-turn execution telemetry."""

    def __init__(self, maxlen: int = 256) -> None:
        if maxlen <= 0:
            raise ValueError(f"maxlen must be positive, got {maxlen}")
        self._maxlen = int(maxlen)
        self._history: deque[TurnTelemetry] = deque(maxlen=self._maxlen)
        self._lock = threading.RLock()

    @property
    def history(self) -> list[TurnTelemetry]:
        with self._lock:
            return list(self._history)

    def record(self, telemetry: TurnTelemetry) -> None:
        with self._lock:
            self._history.append(telemetry)

    def clear(self) -> None:
        with self._lock:
            self._history.clear()

    def latest(self) -> TurnTelemetry | None:
        with self._lock:
            return self._history[-1] if self._history else None

    def summary(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._history)

        count = len(items)
        if count == 0:
            empty = _percentiles(())
            return {
                "count": 0,
                "aborted_count": 0,
                "total_ms": dict(empty),
                "grounding_ms": dict(empty),
                "ax_safety_ms": dict(empty),
                "dispatch_ms": dict(empty),
                "post_eou_ms": dict(empty),
                "cache_hit_rate": 0.0,
                "speculative_hit_rate": 0.0,
            }

        return {
            "count": count,
            "aborted_count": sum(1 for item in items if item.aborted),
            "total_ms": _percentiles([item.total_ms for item in items]),
            "grounding_ms": _percentiles([item.grounding_ms for item in items]),
            "ax_safety_ms": _percentiles([item.ax_safety_ms for item in items]),
            "dispatch_ms": _percentiles([item.dispatch_ms for item in items]),
            "post_eou_ms": _percentiles([item.post_eou_ms for item in items]),
            "cache_hit_rate": sum(1 for item in items if item.cache_hit) / float(count),
            "speculative_hit_rate": sum(1 for item in items if item.speculative_hit) / float(count),
        }

    @staticmethod
    def format_status_line(last: TurnTelemetry) -> str:
        parts = [
            f"[{last.path}]",
            f"total={last.total_ms:.1f}ms",
            f"ground={last.grounding_ms:.1f}ms",
            f"ax={last.ax_safety_ms:.1f}ms",
            f"dispatch={last.dispatch_ms:.1f}ms",
        ]
        if last.post_eou_ms > 0.0:
            parts.append(f"post_eou={last.post_eou_ms:.1f}ms")
        parts.append(f"cache={'hit' if last.cache_hit else 'miss'}")
        parts.append(f"spec={'hit' if last.speculative_hit else 'miss'}")
        if last.aborted:
            parts.append("aborted=true")
        return " ".join(parts)


__all__ = [
    "TelemetryTracker",
    "TurnTelemetry",
]
