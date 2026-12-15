"""Speculative grounding engine with single-flight frame prefill and ROI zoom cascade."""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import threading
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

import numpy as np
from PIL import Image

from clickround.config import GroundingConfig
from clickround.grounding.cache import LRUFramePrefixCache
from clickround.grounding.torch_backend import GroundingBackend
from clickround.grounding.types import FrameSnapshot, GroundingResult, StageTimings


def compute_frame_hash(image: Image.Image) -> int:
    """Compute a deterministic 63-bit content hash for a PIL screenshot."""
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(f"{image.width}x{image.height}:{image.mode}:".encode("ascii"))
    hasher.update(image.tobytes())
    return int.from_bytes(hasher.digest(), "little") & ((1 << 63) - 1)


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50": float(np.percentile(arr, 50.0)),
        "p95": float(np.percentile(arr, 95.0)),
    }


class SpeculativeGroundingEngine:
    """High-level grounding orchestrator with Level-0/1 prefix caching and ROI zoom."""

    def __init__(
        self,
        backend: GroundingBackend,
        config: GroundingConfig | None = None,
        cache: LRUFramePrefixCache | None = None,
    ) -> None:
        self.backend = backend
        self.config = config or GroundingConfig()
        self.cache = cache or LRUFramePrefixCache(
            capacity=self.config.lru_capacity,
            ttl_s=self.config.frame_cache_ttl_s,
        )

        self._lock = threading.RLock()
        self._prefill_cond = threading.Condition(self._lock)
        self._prefill_active = False
        self._active_hash: int | None = None
        # Single-slot pending frame: newer frames overwrite older queued ones to prevent backlog.
        self._pending_frame: tuple[Image.Image, int] | None = None
        self._latest_snapshot: FrameSnapshot | None = None
        self._frame_images: OrderedDict[int, Image.Image] = OrderedDict()

        self._bg_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._queries = 0
        self._roi_zooms = 0
        self._dropped_frames = 0
        self._timings_history: deque[StageTimings] = deque(maxlen=512)

    def warm_up(self) -> None:
        """Load the backend and pin the static Level-0 system prompt prefix."""
        if not self.backend.is_loaded:
            self.backend.load()
        else:
            # Ensure backend pins Level-0 if it supports injected weights without prior load().
            self.backend.load()

    async def awarm_up(self) -> None:
        """Async wrapper for ``warm_up``."""
        await asyncio.to_thread(self.warm_up)

    def _remember_image(self, frame_hash: int, image: Image.Image) -> None:
        with self._lock:
            self._frame_images[frame_hash] = image
            self._frame_images.move_to_end(frame_hash)
            while len(self._frame_images) > max(self.cache.capacity * 2, 16):
                self._frame_images.popitem(last=False)

    def _encode_and_store(self, image: Image.Image, frame_hash: int) -> FrameSnapshot:
        if not self.backend.is_loaded:
            self.warm_up()
        snapshot = self.backend.encode_image_and_prefill_prefix(image, frame_hash)
        self.cache.put(frame_hash, snapshot)
        self._remember_image(frame_hash, image)
        with self._lock:
            self._latest_snapshot = snapshot
        return snapshot

    def submit_frame(
        self,
        image: Image.Image,
        frame_hash: int | None = None,
    ) -> FrameSnapshot:
        """Single-flight frame prefill; drops stale queued frames so only the newest runs."""
        h = compute_frame_hash(image) if frame_hash is None else int(frame_hash)
        cached = self.cache.get(h)
        if cached is not None:
            self._remember_image(h, image)
            with self._lock:
                self._latest_snapshot = cached
            return cached

        with self._prefill_cond:
            if self._prefill_active:
                if self._active_hash != h:
                    if self._pending_frame is not None:
                        self._dropped_frames += 1
                    self._pending_frame = (image, h)
                while self._prefill_active:
                    self._prefill_cond.wait()
                hit = self.cache.get(h)
                if hit is not None:
                    return hit
                if self._latest_snapshot is not None:
                    return self._latest_snapshot
                # Fall through if prefill failed before producing a snapshot.

            self._prefill_active = True
            self._active_hash = h

        current_img = image
        current_hash = h
        latest_snap: FrameSnapshot | None = None
        try:
            while True:
                latest_snap = self._encode_and_store(current_img, current_hash)
                with self._prefill_cond:
                    if self._pending_frame is None:
                        self._prefill_active = False
                        self._active_hash = None
                        self._prefill_cond.notify_all()
                        return latest_snap
                    current_img, current_hash = self._pending_frame
                    self._pending_frame = None
                    self._active_hash = current_hash
        except BaseException:
            with self._prefill_cond:
                self._prefill_active = False
                self._active_hash = None
                self._pending_frame = None
                self._prefill_cond.notify_all()
            raise

    async def asubmit_frame(
        self,
        image: Image.Image,
        frame_hash: int | None = None,
    ) -> FrameSnapshot:
        """Async wrapper for single-flight ``submit_frame``."""
        return await asyncio.to_thread(self.submit_frame, image, frame_hash)

    def submit_frame_nowait(
        self,
        image: Image.Image,
        frame_hash: int | None = None,
    ) -> concurrent.futures.Future[FrameSnapshot]:
        """Schedule non-blocking background prefill on a single worker thread."""
        with self._lock:
            if self._bg_executor is None:
                self._bg_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="clickround-prefill",
                )
            return self._bg_executor.submit(self.submit_frame, image, frame_hash)

    def close(self) -> None:
        """Shut down any background prefill executor."""
        with self._lock:
            executor = self._bg_executor
            self._bg_executor = None
        if executor is not None:
            executor.shutdown(wait=False)

    def _resolve_snapshot(
        self,
        image: Image.Image | None,
        frame_hash: int | None,
    ) -> tuple[FrameSnapshot, Image.Image | None, bool]:
        if frame_hash is not None:
            h = int(frame_hash)
            snap = self.cache.get(h)
            if snap is not None:
                src_img = image if image is not None else self._frame_images.get(h)
                if image is not None:
                    self._remember_image(h, image)
                return snap, src_img, True
            if image is None:
                raise KeyError(f"Frame hash {h} not cached and no image was supplied")
            snap = self._encode_and_store(image, h)
            return snap, image, False

        if image is not None:
            h = compute_frame_hash(image)
            snap = self.cache.get(h)
            if snap is not None:
                self._remember_image(h, image)
                return snap, image, True
            snap = self._encode_and_store(image, h)
            return snap, image, False

        with self._lock:
            latest = self._latest_snapshot
        if latest is not None:
            snap = self.cache.get(latest.frame_hash)
            if snap is not None:
                src_img = self._frame_images.get(snap.frame_hash)
                return snap, src_img, True
        raise RuntimeError("No valid cached frame available; pass `image` or call `submit_frame()`")

    @staticmethod
    def _apply_snapshot_timings(
        result: GroundingResult,
        snapshot: FrameSnapshot,
        *,
        cache_hit: bool,
    ) -> GroundingResult:
        result.timings_ms.cache_hit = cache_hit
        if not cache_hit:
            extra = getattr(snapshot, "_timings_ms", None)
            if isinstance(extra, tuple) and len(extra) == 2:
                vis_ms, pref_ms = float(extra[0]), float(extra[1])
                result.timings_ms.vision_ms = vis_ms
                result.timings_ms.prefix_prefill_ms = pref_ms
                result.timings_ms.total_ms = (
                    vis_ms
                    + pref_ms
                    + result.timings_ms.suffix_prefill_ms
                    + result.timings_ms.decoder_ms
                    + result.timings_ms.postprocess_ms
                )
        return result

    def _run_roi_zoom(
        self,
        source_image: Image.Image,
        instruction: str,
        initial: GroundingResult,
        *,
        threshold: float,
    ) -> GroundingResult:
        width, height = source_image.size
        cx_px = initial.x * width
        cy_px = initial.y * height
        bx0 = initial.bbox[0] * width
        by0 = initial.bbox[1] * height
        bx1 = initial.bbox[2] * width
        by1 = initial.bbox[3] * height
        bw = max(1.0, bx1 - bx0)
        bh = max(1.0, by1 - by0)

        zoom_factor = 2.75
        crop_w = min(width, max(512, int(round(bw * zoom_factor))))
        crop_h = min(height, max(512, int(round(bh * zoom_factor))))
        if crop_w >= width and crop_h >= height and min(width, height) >= 512:
            return initial

        x0 = max(0, min(width - crop_w, int(round(cx_px - crop_w / 2.0))))
        y0 = max(0, min(height - crop_h, int(round(cy_px - crop_h / 2.0))))
        roi_img = source_image.crop((x0, y0, x0 + crop_w, y0 + crop_h))
        if min(crop_w, crop_h) < 512:
            scale = 512.0 / float(max(1, min(crop_w, crop_h)))
            up_w = max(crop_w, int(round(crop_w * scale)))
            up_h = max(crop_h, int(round(crop_h * scale)))
            roi_img = roi_img.resize((up_w, up_h), Image.Resampling.BICUBIC)

        roi_hash = compute_frame_hash(roi_img)
        roi_snap = self.cache.get(roi_hash)
        roi_hit = roi_snap is not None
        if roi_snap is None:
            roi_snap = self.backend.encode_image_and_prefill_prefix(roi_img, roi_hash)
            self.cache.put(roi_hash, roi_snap)

        roi_res = self.backend.ground_with_snapshot(roi_snap, instruction, threshold=threshold)
        self._apply_snapshot_timings(roi_res, roi_snap, cache_hit=roi_hit)

        with self._lock:
            self._roi_zooms += 1

        use_roi = (
            roi_res.decode_reason == "component_centroid"
            and initial.decode_reason != "component_centroid"
        ) or roi_res.confidence >= initial.confidence

        combined_timings = StageTimings(
            vision_ms=initial.timings_ms.vision_ms + roi_res.timings_ms.vision_ms,
            prefix_prefill_ms=(
                initial.timings_ms.prefix_prefill_ms + roi_res.timings_ms.prefix_prefill_ms
            ),
            suffix_prefill_ms=(
                initial.timings_ms.suffix_prefill_ms + roi_res.timings_ms.suffix_prefill_ms
            ),
            decoder_ms=initial.timings_ms.decoder_ms + roi_res.timings_ms.decoder_ms,
            postprocess_ms=initial.timings_ms.postprocess_ms + roi_res.timings_ms.postprocess_ms,
            total_ms=initial.timings_ms.total_ms + roi_res.timings_ms.total_ms,
            cache_hit=initial.timings_ms.cache_hit,
        )

        if not use_roi:
            initial.timings_ms = combined_timings
            return initial

        mapped_x = float(np.clip((x0 + roi_res.x * crop_w) / float(width), 0.0, 1.0))
        mapped_y = float(np.clip((y0 + roi_res.y * crop_h) / float(height), 0.0, 1.0))
        rb0, rb1, rb2, rb3 = roi_res.bbox
        mapped_bbox = (
            float(np.clip((x0 + rb0 * crop_w) / float(width), 0.0, 1.0)),
            float(np.clip((y0 + rb1 * crop_h) / float(height), 0.0, 1.0)),
            float(np.clip((x0 + rb2 * crop_w) / float(width), 0.0, 1.0)),
            float(np.clip((y0 + rb3 * crop_h) / float(height), 0.0, 1.0)),
        )
        return GroundingResult(
            x=mapped_x,
            y=mapped_y,
            confidence=roi_res.confidence,
            bbox=mapped_bbox,
            decode_reason=roi_res.decode_reason,
            area_ratio=roi_res.area_ratio,
            ambiguity=roi_res.ambiguity,
            grid_hw=roi_res.grid_hw,
            pixel_shuffle_factor=roi_res.pixel_shuffle_factor,
            timings_ms=combined_timings,
        )

    def ground(
        self,
        instruction: str,
        image: Image.Image | None = None,
        frame_hash: int | None = None,
        allow_roi_zoom: bool = True,
        *,
        threshold: float = 0.5,
    ) -> GroundingResult:
        """Ground ``instruction`` against a cached or fresh frame with optional ROI zoom."""
        if not self.backend.is_loaded:
            self.warm_up()

        snapshot, source_image, cache_hit = self._resolve_snapshot(image, frame_hash)
        result = self.backend.ground_with_snapshot(snapshot, instruction, threshold=threshold)
        self._apply_snapshot_timings(result, snapshot, cache_hit=cache_hit)

        if (
            allow_roi_zoom
            and source_image is not None
            and (
                result.confidence < self.config.roi_zoom_threshold
                or result.decode_reason != "component_centroid"
            )
        ):
            result = self._run_roi_zoom(
                source_image,
                instruction,
                result,
                threshold=threshold,
            )

        with self._lock:
            self._queries += 1
            self._timings_history.append(result.timings_ms)
        return result

    def ground_many(
        self,
        instructions: Sequence[str],
        image: Image.Image | None = None,
        frame_hash: int | None = None,
        *,
        threshold: float = 0.5,
    ) -> list[GroundingResult]:
        """Ground multiple instructions sharing one cached frame snapshot."""
        if not instructions:
            return []
        if not self.backend.is_loaded:
            self.warm_up()

        snapshot, _, cache_hit = self._resolve_snapshot(image, frame_hash)
        results = self.backend.ground_batch_with_snapshot(
            snapshot, instructions, threshold=threshold
        )
        for idx, res in enumerate(results):
            # Only the first query in a cold miss inherits the frame prefill timing.
            self._apply_snapshot_timings(res, snapshot, cache_hit=cache_hit or idx > 0)
            with self._lock:
                self._queries += 1
                self._timings_history.append(res.timings_ms)
        return results

    def stats(self) -> dict[str, Any]:
        """Expose cache hit/miss/eviction telemetry and p50/p95 stage timings."""
        cache_stats = self.cache.stats()
        with self._lock:
            history = list(self._timings_history)
            queries = self._queries
            roi_zooms = self._roi_zooms
            dropped_frames = self._dropped_frames

        stage_names = (
            "vision_ms",
            "prefix_prefill_ms",
            "suffix_prefill_ms",
            "decoder_ms",
            "postprocess_ms",
            "total_ms",
        )
        timings_summary = {
            name: _percentiles([getattr(item, name) for item in history])
            for name in stage_names
        }
        return {
            "cache": {**asdict(cache_stats), "hit_rate": cache_stats.hit_rate},
            "queries": queries,
            "roi_zooms": roi_zooms,
            "dropped_frames": dropped_frames,
            "timings_ms": timings_summary,
        }


__all__ = [
    "SpeculativeGroundingEngine",
    "compute_frame_hash",
]
