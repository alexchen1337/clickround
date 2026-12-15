"""Core dataclasses for visual grounding inputs, cache snapshots, and results."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StageTimings:
    """Per-stage latency breakdown in milliseconds for a single grounding query."""

    vision_ms: float = 0.0
    prefix_prefill_ms: float = 0.0
    suffix_prefill_ms: float = 0.0
    decoder_ms: float = 0.0
    postprocess_ms: float = 0.0
    total_ms: float = 0.0
    cache_hit: bool = False


@dataclass
class GroundingResult:
    """Normalized click prediction, diagnostics, and stage timings."""

    x: float
    y: float
    confidence: float
    bbox: tuple[float, float, float, float]
    decode_reason: str
    area_ratio: float
    ambiguity: float
    grid_hw: tuple[int, int]
    pixel_shuffle_factor: int
    timings_ms: StageTimings = field(default_factory=StageTimings)

    def to_pixels(self, width: int, height: int) -> tuple[float, float]:
        """Map normalized [0, 1] coordinates back to pixel coordinates."""
        return (self.x * float(width), self.y * float(height))


@dataclass
class FrameSnapshot:
    """Cached per-frame visual features and Level-1 prefix KV/recurrent state."""

    frame_hash: int = 0
    grid_thw: tuple[int, int, int] = (1, 0, 0)
    grid_hw: tuple[int, int] = (0, 0)
    processed_hw: tuple[int, int] = (0, 0)
    image_size: tuple[int, int] = (0, 0)
    created_at: float = field(default_factory=time.monotonic)
    prefix_max_pos: int = 0
    rope_delta: int = 0
    prefix_seq_len: int = 0
    vision_tokens: Any = None
    stage_a_visual_map: Any = None
    prefix_cache_state: Any = None
