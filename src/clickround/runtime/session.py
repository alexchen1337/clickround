"""Unified Clickround runtime session orchestrating bridge, grounding, planner, safety, and voice."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import re
import sys
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from clickround.actions.fast_path import FastPathRouter
from clickround.actions.planner import RollingContext, ScreenDelta, StreamingActionPlanner
from clickround.actions.safety import SafetyGate, SafetyVerdict
from clickround.actions.schema import (
    Action,
    ActionPlan,
    AnnotateAction,
    ClickAction,
    DoneAction,
    DoubleClickAction,
    DragAction,
    KeyComboAction,
    OpenAppAction,
    RightClickAction,
    ScrollAction,
    SpeakStatusAction,
    TypeTextAction,
    WaitAction,
)
from clickround.audio.ring_buffer import AudioRingBuffer, EnergyVAD
from clickround.audio.speculative_voice import SpeculativeVoiceController, VoiceDecision
from clickround.audio.streaming_asr import StreamingASR, TranscriptEvent, create_streaming_asr
from clickround.bridge import (
    AXElement,
    AXSnapshot,
    CapturedFrame,
    DesktopBridge,
    HumanInterruptEvent,
    OverlaySpec,
    create_desktop_bridge,
)
from clickround.config import ClickroundConfig, GroundingConfig
from clickround.grounding.engine import SpeculativeGroundingEngine, compute_frame_hash
from clickround.grounding.types import FrameSnapshot, GroundingResult, StageTimings
from clickround.runtime.telemetry import TelemetryTracker, TurnTelemetry

ConfirmCallback = Callable[[Action, SafetyVerdict], Awaitable[bool] | bool]

_SIMULATED_WIDGETS: tuple[tuple[str, str, str, str, tuple[float, float, float, float]], ...] = (
    ("menu_file", "AXMenuBarItem", "File", "File", (0.14, 0.005, 0.19, 0.035)),
    ("menu_edit", "AXMenuBarItem", "Edit", "Edit", (0.20, 0.005, 0.25, 0.035)),
    ("menu_view", "AXMenuBarItem", "View", "View", (0.26, 0.005, 0.31, 0.035)),
    ("search", "AXTextField", "Search Input", "Search", (0.12, 0.155, 0.58, 0.210)),
    ("btn_search", "AXButton", "Search", "Search", (0.60, 0.155, 0.72, 0.210)),
    ("btn_settings", "AXButton", "Settings", "Settings", (0.74, 0.155, 0.88, 0.210)),
    ("items_list", "AXScrollArea", "Items", "Items", (0.12, 0.240, 0.52, 0.670)),
    ("message", "AXTextArea", "Message", "Message", (0.55, 0.240, 0.88, 0.520)),
    ("btn_cancel", "AXButton", "Cancel", "Cancel", (0.12, 0.730, 0.27, 0.800)),
    ("btn_delete", "AXButton", "Delete", "Delete", (0.30, 0.730, 0.45, 0.800)),
    ("btn_submit", "AXButton", "Submit", "Submit", (0.56, 0.730, 0.71, 0.800)),
    ("btn_send", "AXButton", "Send", "Send", (0.73, 0.730, 0.88, 0.800)),
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ACTION_FILLER_TOKENS = frozenset(
    {
        "click",
        "tap",
        "press",
        "double",
        "right",
        "left",
        "the",
        "a",
        "an",
        "on",
        "in",
        "into",
        "to",
        "at",
        "button",
        "btn",
        "tab",
        "menu",
        "item",
        "field",
        "box",
        "area",
        "bar",
        "panel",
        "now",
        "please",
    }
)


class SimulatedGroundingBackend:
    """Deterministic sub-millisecond grounding backend matching ``SimulatedDesktopBridge``."""

    def __init__(
        self,
        bridge: Any | None = None,
        *,
        model_id: str = "simulated/seg2click",
        pixel_shuffle_factor: int = 32,
    ) -> None:
        self._bridge = bridge
        self._model_id = str(model_id)
        self._pixel_shuffle_factor = int(pixel_shuffle_factor)
        self._loaded = False

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def pixel_shuffle_factor(self) -> int:
        return self._pixel_shuffle_factor

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def _candidate_boxes(self) -> list[tuple[str, str, str, tuple[float, float, float, float]]]:
        candidates: list[tuple[str, str, str, tuple[float, float, float, float]]] = []
        if self._bridge is not None:
            widgets = getattr(self._bridge, "_widgets", None)
            if widgets:
                for w in widgets:
                    candidates.append((w.widget_id, w.role, w.title or w.label, w.bbox))
            dropdown = getattr(self._bridge, "_dropdown_items", None)
            if callable(dropdown):
                for label, bbox in dropdown():
                    candidates.append((f"menu_{label.lower()}", "AXMenuItem", label, bbox))
            rows = getattr(self._bridge, "_visible_list_rows", None)
            if callable(rows):
                for idx, text, bbox in rows():
                    candidates.append((f"row_{idx}", "AXStaticText", text, bbox))
        if not candidates:
            for wid, role, title, _label, bbox in _SIMULATED_WIDGETS:
                candidates.append((wid, role, title, bbox))
        return candidates

    def _match_target(self, instruction: str) -> tuple[tuple[float, float, float, float], float, str]:
        raw = instruction.strip()
        lower = raw.lower()
        tokens = _TOKEN_RE.findall(lower)
        content_tokens = [tok for tok in tokens if tok not in _ACTION_FILLER_TOKENS]
        if not content_tokens:
            content_tokens = tokens

        wants_input = any(k in tokens for k in ("input", "field", "box", "textarea", "type", "enter"))
        wants_button = any(k in tokens for k in ("button", "btn"))

        best_bbox = (0.5, 0.5, 0.5, 0.5)
        best_score = -1.0
        best_reason = "center_fallback"

        for wid, role, title, bbox in self._candidate_boxes():
            title_low = title.lower()
            title_tokens = _TOKEN_RE.findall(title_low)
            score = 0.0
            if title_low == lower:
                score += 100.0
            elif content_tokens and " ".join(content_tokens) == title_low:
                score += 90.0
            elif title_low in lower:
                score += 45.0 + float(len(title_tokens)) * 5.0

            if content_tokens and title_tokens:
                overlap = len(set(content_tokens) & set(title_tokens))
                if overlap > 0:
                    score += overlap * 18.0 + (overlap / float(len(title_tokens))) * 10.0

            if wants_input and role in ("AXTextField", "AXTextArea"):
                score += 12.0
            if wants_button and role == "AXButton":
                score += 12.0
            if wid == "search" and "search input" in lower:
                score += 25.0

            if score > best_score:
                best_score = score
                best_bbox = bbox
                best_reason = "component_centroid" if score > 0.0 else "center_fallback"

        if best_score <= 0.0:
            return (0.5, 0.5, 0.5, 0.5), 0.15, "center_fallback"
        return best_bbox, 0.96, best_reason

    def encode_image_and_prefill_prefix(self, image: Image.Image, frame_hash: int) -> FrameSnapshot:
        t0 = time.perf_counter()
        if not self._loaded:
            self.load()
        w, h = image.size
        grid_h = max(1, h // self._pixel_shuffle_factor)
        grid_w = max(1, w // self._pixel_shuffle_factor)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        snap = FrameSnapshot(
            frame_hash=int(frame_hash),
            grid_thw=(1, grid_h * 2, grid_w * 2),
            grid_hw=(grid_h, grid_w),
            processed_hw=(grid_h * self._pixel_shuffle_factor, grid_w * self._pixel_shuffle_factor),
            image_size=(w, h),
            prefix_max_pos=grid_h * grid_w + 16,
            rope_delta=0,
            prefix_seq_len=grid_h * grid_w + 16,
        )
        snap._timings_ms = (elapsed_ms * 0.5, elapsed_ms * 0.5)  # type: ignore[attr-defined]
        return snap

    def ground_with_snapshot(
        self,
        snapshot: FrameSnapshot,
        instruction: str,
        *,
        threshold: float = 0.5,
    ) -> GroundingResult:
        del threshold
        t0 = time.perf_counter()
        bbox, confidence, reason = self._match_target(instruction)
        cx = (bbox[0] + bbox[2]) * 0.5
        cy = (bbox[1] + bbox[3]) * 0.5
        area_ratio = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        total_ms = (time.perf_counter() - t0) * 1000.0
        return GroundingResult(
            x=float(cx),
            y=float(cy),
            confidence=float(confidence),
            bbox=bbox,
            decode_reason=reason,
            area_ratio=float(area_ratio),
            ambiguity=0.0,
            grid_hw=snapshot.grid_hw,
            pixel_shuffle_factor=self._pixel_shuffle_factor,
            timings_ms=StageTimings(
                suffix_prefill_ms=total_ms * 0.4,
                decoder_ms=total_ms * 0.4,
                postprocess_ms=total_ms * 0.2,
                total_ms=total_ms,
                cache_hit=True,
            ),
        )

    def ground_batch_with_snapshot(
        self,
        snapshot: FrameSnapshot,
        instructions: Sequence[str],
        *,
        threshold: float = 0.5,
    ) -> list[GroundingResult]:
        return [
            self.ground_with_snapshot(snapshot, instr, threshold=threshold)
            for instr in instructions
        ]

    def ground_full_no_cache(
        self,
        image: Image.Image,
        instruction: str,
        *,
        threshold: float = 0.5,
    ) -> GroundingResult:
        snap = self.encode_image_and_prefill_prefix(image, compute_frame_hash(image))
        res = self.ground_with_snapshot(snap, instruction, threshold=threshold)
        res.timings_ms.cache_hit = False
        return res


@dataclass(slots=True)
class SessionTurnResult:
    """Outcome summary and telemetry for a single executed text or voice turn."""

    success: bool
    aborted_by_human: bool
    steps_executed: int
    actions: list[Action]
    groundings: list[GroundingResult]
    safety_blocked: list[SafetyVerdict]
    telemetry: TurnTelemetry
    message: str = ""


def _create_grounding_backend(
    cfg: GroundingConfig,
    bridge: DesktopBridge | None = None,
) -> Any:
    backend_kind = cfg.backend
    if backend_kind == "mock":
        return SimulatedGroundingBackend(bridge=bridge, model_id=cfg.model_id)
    if backend_kind == "auto" and sys.platform == "darwin":
        try:
            import mlx.core  # noqa: F401
            import mlx_vlm  # noqa: F401

            backend_kind = "mlx"
        except ImportError:
            backend_kind = "torch"
    elif backend_kind == "auto":
        backend_kind = "torch"

    if backend_kind == "mlx":
        from clickround.grounding.mlx_backend import MLXSeg2ClickBackend

        return MLXSeg2ClickBackend(
            model_id=cfg.model_id,
            min_pixels=cfg.min_pixels,
            max_pixels=cfg.max_pixels,
        )

    from clickround.grounding.torch_backend import TorchSeg2ClickBackend

    return TorchSeg2ClickBackend(
        model_id=cfg.model_id,
        min_pixels=cfg.min_pixels,
        max_pixels=cfg.max_pixels,
    )


def _call_with_accepted_kwargs(fn: Callable[..., Any], candidates: dict[str, Any]) -> Any:
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return fn(**candidates)
    kwargs = {k: v for k, v in candidates.items() if k in params}
    return fn(**kwargs)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _normalize_actions_output(raw: Any) -> tuple[list[Action], bool, str]:
    if raw is None:
        return [], False, "system2_llm"
    if isinstance(raw, ActionPlan):
        return list(raw.actions), bool(raw.done), str(raw.source)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return list(raw), False, "system2_llm"
    return [raw], isinstance(raw, DoneAction), "system2_llm"


def _normalize_transcript_events(raw: Any) -> list[TranscriptEvent]:
    if raw is None:
        return []
    if isinstance(raw, TranscriptEvent):
        return [raw]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [item for item in raw if item is not None]
    return [raw]


def _normalize_voice_decisions(raw: Any) -> list[VoiceDecision]:
    if raw is None:
        return []
    if isinstance(raw, VoiceDecision):
        return [raw]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [item for item in raw if item is not None]
    return [raw]


def _is_decision_committed(decision: Any) -> bool:
    kind = str(getattr(decision, "kind", "") or getattr(decision, "decision_type", "")).lower()
    if kind:
        return kind in ("commit", "execute", "committed")
    if hasattr(decision, "committed"):
        return bool(decision.committed)
    if hasattr(decision, "should_execute"):
        return bool(decision.should_execute)
    return bool(getattr(decision, "is_final", False))


def _is_decision_interrupt(decision: Any) -> bool:
    if getattr(decision, "is_interrupt", False):
        return True
    kind = str(getattr(decision, "kind", "") or getattr(decision, "decision_type", "")).lower()
    return kind in ("interrupt", "cancel", "abort", "stop")


def _is_decision_steer(decision: Any) -> bool:
    if getattr(decision, "is_steer", False):
        return True
    kind = str(getattr(decision, "kind", "") or getattr(decision, "decision_type", "")).lower()
    return kind in ("steer", "correction")


def _extract_decision_transcript(decision: Any) -> str:
    for attr in ("transcript", "text", "instruction", "utterance"):
        val = getattr(decision, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_decision_actions(decision: Any) -> list[Action]:
    plan = getattr(decision, "plan", None)
    if isinstance(plan, ActionPlan):
        return list(plan.actions)
    actions = getattr(decision, "actions", None)
    if isinstance(actions, Sequence) and not isinstance(actions, (str, bytes)):
        return list(actions)
    action = getattr(decision, "action", None)
    if isinstance(action, ActionPlan):
        return list(action.actions)
    if action is not None:
        return [action]
    return []


class ClickroundSession:
    """Unified session runtime connecting bridge, grounding, planner, safety, and voice."""

    def __init__(
        self,
        config: ClickroundConfig | None = None,
        *,
        bridge: DesktopBridge | None = None,
        engine: SpeculativeGroundingEngine | None = None,
        planner: StreamingActionPlanner | None = None,
        safety_gate: SafetyGate | None = None,
        asr: StreamingASR | None = None,
        confirm_callback: ConfirmCallback | None = None,
    ) -> None:
        self.config = config or ClickroundConfig()
        if bridge is not None:
            self.bridge = bridge
        else:
            self.bridge = create_desktop_bridge(
                self.config.daemon,
                simulated=(self.config.grounding.backend == "mock"),
            )
        self.engine = engine
        if planner is not None:
            self.planner: StreamingActionPlanner | None = planner
        elif self.config.planner.provider != "fast_only":
            self.planner = StreamingActionPlanner(self.config.planner)
        else:
            self.planner = None
        self.safety_gate = safety_gate or SafetyGate(self.config.safety)
        self.asr = asr
        self.confirm_callback = confirm_callback

        self.telemetry = TelemetryTracker()
        self.abort_event = asyncio.Event()
        self.last_turn_result: SessionTurnResult | None = None

        self._fast_path = FastPathRouter()
        self._steering_queue: asyncio.Queue[str] = asyncio.Queue()
        self._pending_voice_decisions: deque[VoiceDecision] = deque()
        self._annotations: list[dict[str, Any]] = []

        self._audio_ring: AudioRingBuffer | None = None
        self._vad: EnergyVAD | None = None
        self._voice_controller: SpeculativeVoiceController | None = None
        self._speculative_hit_ready = False

        self._latest_frame: CapturedFrame | None = None
        self._started = False
        self._voice_started = False
        self._human_interrupt_received = False
        self._last_interrupt_event: HumanInterruptEvent | None = None
        self._exec_lock = asyncio.Lock()

    async def __aenter__(self) -> ClickroundSession:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def start(self) -> None:
        if self._started:
            return
        self.abort_event.clear()
        self._human_interrupt_received = False
        self.bridge.set_frame_callback(self._on_frame)
        self.bridge.set_interrupt_callback(self._on_interrupt)
        self.bridge.set_audio_callback(self._on_audio_pcm)

        await self.bridge.connect()
        await self.bridge.start_stream(
            fps=self.config.daemon.fps,
            width=self.config.daemon.capture_width,
            height=self.config.daemon.capture_height,
        )
        self._latest_frame = await self.bridge.latest_frame()
        if self._latest_frame is not None and self.engine is not None:
            with contextlib.suppress(Exception):
                self.engine.submit_frame_nowait(
                    self._latest_frame.image,
                    self._latest_frame.frame_hash,
                )
        self._started = True

    async def close(self) -> None:
        if self._voice_started:
            with contextlib.suppress(Exception):
                await self.stop_voice()
        if self.asr is not None:
            close_fn = getattr(self.asr, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    await _maybe_await(close_fn())
        self.bridge.set_frame_callback(None)
        self.bridge.set_interrupt_callback(None)
        self.bridge.set_audio_callback(None)
        with contextlib.suppress(Exception):
            await self.bridge.stop_stream()
        with contextlib.suppress(Exception):
            await self.bridge.close()
        if self.engine is not None:
            with contextlib.suppress(Exception):
                self.engine.close()
        self._started = False

    async def start_voice(self) -> None:
        if not self._started:
            await self.start()
        await self._ensure_voice_pipeline()
        await self.bridge.start_audio(
            sample_rate=self.config.voice.sample_rate,
            chunk_ms=self.config.voice.chunk_ms,
        )
        self._voice_started = True

    async def stop_voice(self) -> None:
        self._voice_started = False
        with contextlib.suppress(Exception):
            await self.bridge.stop_audio()

    def _on_frame(self, frame: CapturedFrame) -> None:
        self._latest_frame = frame
        if self.engine is not None:
            with contextlib.suppress(Exception):
                self.engine.submit_frame_nowait(frame.image, frame.frame_hash)
        if self._voice_controller is not None:
            for method_name in ("on_frame", "update_frame", "set_frame"):
                fn = getattr(self._voice_controller, method_name, None)
                if callable(fn):
                    with contextlib.suppress(Exception):
                        _call_with_accepted_kwargs(fn, {"frame": frame, "image": frame.image})
                    break

    def _on_interrupt(self, event: HumanInterruptEvent) -> None:
        self._human_interrupt_received = True
        self._last_interrupt_event = event
        self.interrupt()

    async def _on_audio_pcm(self, ts_ns: int, sample_rate: int, samples: np.ndarray) -> None:
        del ts_ns
        await self.process_audio_chunk(samples, sample_rate=sample_rate)

    def _drain_steering_queue(self) -> list[str]:
        items: list[str] = []
        while True:
            try:
                items.append(self._steering_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return items

    def steer(self, instruction: str) -> None:
        text = instruction.strip()
        if not text:
            return
        if self._fast_path.is_interrupt_or_cancel(text):
            self.interrupt()
            return
        self._steering_queue.put_nowait(text)

    def interrupt(self) -> None:
        self.abort_event.set()
        self._drain_steering_queue()
        self._pending_voice_decisions.clear()
        self._speculative_hit_ready = False
        if self._voice_controller is not None:
            for method_name in ("reset", "cancel", "clear"):
                fn = getattr(self._voice_controller, method_name, None)
                if callable(fn):
                    with contextlib.suppress(Exception):
                        fn()
                    break

    def _ensure_engine(self) -> SpeculativeGroundingEngine:
        if self.engine is None:
            backend = _create_grounding_backend(self.config.grounding, bridge=self.bridge)
            self.engine = SpeculativeGroundingEngine(backend=backend, config=self.config.grounding)
            if self._latest_frame is not None:
                with contextlib.suppress(Exception):
                    self.engine.submit_frame_nowait(
                        self._latest_frame.image,
                        self._latest_frame.frame_hash,
                    )
        return self.engine

    async def _ensure_voice_pipeline(self) -> None:
        if self._audio_ring is None:
            cap = max(self.config.voice.sample_rate * 30, 16000)
            self._audio_ring = AudioRingBuffer(capacity_samples=cap)
        if self._vad is None:
            self._vad = EnergyVAD(
                sample_rate=self.config.voice.sample_rate,
                frame_ms=self.config.voice.chunk_ms,
                eou_silence_ms=self.config.voice.eou_silence_ms,
            )
        if self.asr is None:
            self.asr = create_streaming_asr(self.config.voice)
        if not getattr(self.asr, "_started", False):
            start_fn = getattr(self.asr, "start", None)
            if callable(start_fn):
                await _maybe_await(start_fn())
        if self._voice_controller is None:
            engine = self._ensure_engine()
            self._voice_controller = SpeculativeVoiceController(
                engine=engine,
                bridge=self.bridge,
                router=self._fast_path,
                config=self.config.voice,
            )

    async def _ensure_frame(self) -> CapturedFrame:
        frame = await self.bridge.latest_frame()
        if frame is None:
            frame = await self.bridge.wait_for_frame(timeout_s=1.0)
        if frame is None:
            raise RuntimeError("No desktop frame available from bridge")
        self._latest_frame = frame
        return frame

    async def _update_hud(
        self,
        *,
        active: bool = True,
        status: str = "",
        transcript: str = "",
        target_bbox: tuple[float, float, float, float] | None = None,
        click_point: tuple[float, float] | None = None,
        latency_ms: float | None = None,
        safety_countdown: dict[str, Any] | None = None,
    ) -> None:
        if not self.config.daemon.show_hud:
            return
        spec = OverlaySpec(
            active=active,
            status=status,
            transcript=transcript,
            target_bbox=target_bbox,
            click_point=click_point,
            latency_ms=latency_ms,
            safety_countdown=safety_countdown,
            annotations=list(self._annotations),
        )
        with contextlib.suppress(Exception):
            await self.bridge.set_overlay(spec)

    async def _check_aborted(self) -> bool:
        if self.abort_event.is_set():
            return True
        if await self.bridge.is_human_overridden():
            self._human_interrupt_received = True
            self.abort_event.set()
            return True
        return False

    async def _ground_target(
        self,
        target: str,
        frame: CapturedFrame,
        *,
        precomputed_grounding: GroundingResult | None = None,
    ) -> tuple[GroundingResult, float, bool]:
        if precomputed_grounding is not None:
            return precomputed_grounding, 0.0, False
        engine = self._ensure_engine()
        t0 = time.perf_counter()
        result = await asyncio.to_thread(
            engine.ground,
            target,
            frame.image,
            frame.frame_hash,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return result, elapsed_ms, True

    async def _evaluate_and_confirm(
        self,
        action: Action,
        ax_elem: AXElement | None,
        *,
        instruction: str,
        target_bbox: tuple[float, float, float, float] | None,
        click_point: tuple[float, float] | None,
        safety_blocked: list[SafetyVerdict],
    ) -> tuple[bool, bool]:
        verdict = await _maybe_await(self.safety_gate.evaluate(action, ax_elem))
        if getattr(verdict, "requires_confirmation", False):
            total_s = float(self.config.safety.confirm_countdown_s)
            label = str(getattr(verdict, "reason", "") or "Confirm destructive action")
            await self._update_hud(
                status=f"Confirm: {label}",
                transcript=instruction,
                target_bbox=target_bbox,
                click_point=click_point,
                safety_countdown={
                    "label": label,
                    "remaining_s": total_s,
                    "total_s": total_s,
                },
            )
            if self.confirm_callback is not None:
                approved = bool(await _maybe_await(self.confirm_callback(action, verdict)))
                await self._update_hud(
                    status="Confirmed" if approved else "Blocked by confirmation",
                    transcript=instruction,
                    target_bbox=target_bbox,
                    click_point=click_point,
                    safety_countdown=None,
                )
                if await self._check_aborted():
                    safety_blocked.append(verdict)
                    return False, True
                if not approved:
                    safety_blocked.append(verdict)
                    return False, False
                return True, False

            if total_s <= 0.0:
                await self._update_hud(
                    status="Executing",
                    transcript=instruction,
                    target_bbox=target_bbox,
                    click_point=click_point,
                    safety_countdown=None,
                )
                return True, False

            deadline = time.monotonic() + total_s
            while True:
                if await self._check_aborted():
                    await self._update_hud(
                        status="Cancelled",
                        transcript=instruction,
                        target_bbox=target_bbox,
                        click_point=click_point,
                        safety_countdown=None,
                    )
                    safety_blocked.append(verdict)
                    return False, True
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                await self._update_hud(
                    status=f"Confirm in {remaining:.1f}s",
                    transcript=instruction,
                    target_bbox=target_bbox,
                    click_point=click_point,
                    safety_countdown={
                        "label": label,
                        "remaining_s": round(remaining, 2),
                        "total_s": total_s,
                    },
                )
                try:
                    await asyncio.wait_for(self.abort_event.wait(), timeout=min(0.05, remaining))
                except asyncio.TimeoutError:
                    pass
            await self._update_hud(
                status="Executing",
                transcript=instruction,
                target_bbox=target_bbox,
                click_point=click_point,
                safety_countdown=None,
            )
            return True, False

        if not getattr(verdict, "allowed", True):
            safety_blocked.append(verdict)
            await self._update_hud(
                status="Blocked by safety gate",
                transcript=instruction,
                target_bbox=target_bbox,
                click_point=click_point,
                safety_countdown=None,
            )
            return False, False
        return True, False

    async def _sleep_abortable(self, seconds: float) -> bool:
        remaining = max(0.0, float(seconds))
        if remaining <= 0.0:
            return await self._check_aborted()
        deadline = time.monotonic() + remaining
        while True:
            if await self._check_aborted():
                return True
            left = deadline - time.monotonic()
            if left <= 0.0:
                return False
            try:
                await asyncio.wait_for(self.abort_event.wait(), timeout=min(0.05, left))
            except asyncio.TimeoutError:
                pass

    async def _execute_single_action(
        self,
        action: Action,
        *,
        instruction: str,
        turn_start_t: float,
        actions_out: list[Action],
        groundings_out: list[GroundingResult],
        safety_blocked_out: list[SafetyVerdict],
        precomputed_grounding: GroundingResult | None = None,
        last_clicked_target: str | None = None,
    ) -> dict[str, Any]:
        grounding_ms = 0.0
        ax_safety_ms = 0.0
        dispatch_ms = 0.0
        cache_hit = False
        clicked_target_out: str | None = None

        if await self._check_aborted():
            return {
                "executed": False,
                "aborted": True,
                "blocked": False,
                "done": False,
                "grounding_ms": 0.0,
                "ax_safety_ms": 0.0,
                "dispatch_ms": 0.0,
                "cache_hit": False,
                "clicked_target": last_clicked_target,
            }

        if isinstance(action, DoneAction):
            return {
                "executed": False,
                "aborted": False,
                "blocked": False,
                "done": True,
                "done_message": action.summary or "Done",
                "grounding_ms": 0.0,
                "ax_safety_ms": 0.0,
                "dispatch_ms": 0.0,
                "cache_hit": False,
                "clicked_target": last_clicked_target,
            }

        frame = await self._ensure_frame()
        x: float | None = None
        y: float | None = None
        from_xy: tuple[float, float] | None = None
        to_xy: tuple[float, float] | None = None
        target_bbox: tuple[float, float, float, float] | None = None
        need_focus_click = False

        if isinstance(action, (ClickAction, DoubleClickAction, RightClickAction)):
            if action.x is not None and action.y is not None:
                x, y = float(action.x), float(action.y)
            elif precomputed_grounding is not None:
                x, y = precomputed_grounding.x, precomputed_grounding.y
                target_bbox = precomputed_grounding.bbox
                groundings_out.append(precomputed_grounding)
                cache_hit = cache_hit or precomputed_grounding.timings_ms.cache_hit
            elif action.target:
                res, g_ms, ran_engine = await self._ground_target(action.target, frame)
                grounding_ms += g_ms
                if ran_engine:
                    cache_hit = cache_hit or res.timings_ms.cache_hit
                groundings_out.append(res)
                x, y = res.x, res.y
                target_bbox = res.bbox
            else:
                x, y = 0.5, 0.5
        elif isinstance(action, DragAction):
            if action.from_xy is not None:
                from_xy = (float(action.from_xy[0]), float(action.from_xy[1]))
            elif action.from_target:
                res_from, g_ms, _ = await self._ground_target(action.from_target, frame)
                grounding_ms += g_ms
                cache_hit = cache_hit or res_from.timings_ms.cache_hit
                groundings_out.append(res_from)
                from_xy = (res_from.x, res_from.y)
            else:
                from_xy = (0.5, 0.5)

            if action.to_xy is not None:
                to_xy = (float(action.to_xy[0]), float(action.to_xy[1]))
            elif action.to_target:
                res_to, g_ms, _ = await self._ground_target(action.to_target, frame)
                grounding_ms += g_ms
                cache_hit = cache_hit or res_to.timings_ms.cache_hit
                groundings_out.append(res_to)
                to_xy = (res_to.x, res_to.y)
                target_bbox = res_to.bbox
            else:
                to_xy = (0.5, 0.5)
            x, y = to_xy
        elif isinstance(action, ScrollAction):
            if action.x is not None and action.y is not None:
                x, y = float(action.x), float(action.y)
            elif action.target:
                if precomputed_grounding is not None:
                    res = precomputed_grounding
                else:
                    res, g_ms, _ = await self._ground_target(action.target, frame)
                    grounding_ms += g_ms
                    cache_hit = cache_hit or res.timings_ms.cache_hit
                groundings_out.append(res)
                x, y = res.x, res.y
                target_bbox = res.bbox
            else:
                x, y = 0.5, 0.5
        elif isinstance(action, TypeTextAction):
            if action.target and action.target != last_clicked_target:
                need_focus_click = True
                if precomputed_grounding is not None:
                    res = precomputed_grounding
                else:
                    res, g_ms, _ = await self._ground_target(action.target, frame)
                    grounding_ms += g_ms
                    cache_hit = cache_hit or res.timings_ms.cache_hit
                groundings_out.append(res)
                x, y = res.x, res.y
                target_bbox = res.bbox
        elif isinstance(action, AnnotateAction):
            if action.bbox is not None:
                target_bbox = tuple(float(v) for v in action.bbox)  # type: ignore[assignment]
            elif action.target:
                res, g_ms, _ = await self._ground_target(action.target, frame)
                grounding_ms += g_ms
                cache_hit = cache_hit or res.timings_ms.cache_hit
                groundings_out.append(res)
                target_bbox = res.bbox
                x, y = res.x, res.y

        if await self._check_aborted():
            return {
                "executed": False,
                "aborted": True,
                "blocked": False,
                "done": False,
                "grounding_ms": grounding_ms,
                "ax_safety_ms": ax_safety_ms,
                "dispatch_ms": dispatch_ms,
                "cache_hit": cache_hit,
                "clicked_target": last_clicked_target,
            }

        t_s0 = time.perf_counter()
        ax_elem: AXElement | None = None
        if isinstance(action, DragAction):
            if to_xy is not None:
                ax_elem = await self.bridge.ax_hit_test(*to_xy)
            if ax_elem is None and from_xy is not None:
                ax_elem = await self.bridge.ax_hit_test(*from_xy)
            if target_bbox is None and ax_elem is not None and ax_elem.bbox is not None:
                target_bbox = ax_elem.bbox
        elif x is not None and y is not None:
            ax_elem = await self.bridge.ax_hit_test(x, y)
            if target_bbox is None and ax_elem is not None and ax_elem.bbox is not None:
                target_bbox = ax_elem.bbox

        click_pt = (x, y) if (x is not None and y is not None) else None
        approved, confirm_aborted = await self._evaluate_and_confirm(
            action,
            ax_elem,
            instruction=instruction,
            target_bbox=target_bbox,
            click_point=click_pt,
            safety_blocked=safety_blocked_out,
        )
        ax_safety_ms += (time.perf_counter() - t_s0) * 1000.0
        if confirm_aborted:
            return {
                "executed": False,
                "aborted": True,
                "blocked": True,
                "done": False,
                "grounding_ms": grounding_ms,
                "ax_safety_ms": ax_safety_ms,
                "dispatch_ms": dispatch_ms,
                "cache_hit": cache_hit,
                "clicked_target": last_clicked_target,
            }
        if not approved:
            return {
                "executed": False,
                "aborted": False,
                "blocked": True,
                "done": False,
                "grounding_ms": grounding_ms,
                "ax_safety_ms": ax_safety_ms,
                "dispatch_ms": dispatch_ms,
                "cache_hit": cache_hit,
                "clicked_target": last_clicked_target,
            }

        if await self._check_aborted():
            return {
                "executed": False,
                "aborted": True,
                "blocked": False,
                "done": False,
                "grounding_ms": grounding_ms,
                "ax_safety_ms": ax_safety_ms,
                "dispatch_ms": dispatch_ms,
                "cache_hit": cache_hit,
                "clicked_target": last_clicked_target,
            }

        speed = self.config.daemon.mouse_speed
        t_d0 = time.perf_counter()
        status_label = f"Executed {action.kind}"

        if isinstance(action, ClickAction):
            assert x is not None and y is not None
            await self.bridge.click(x, y, button=action.button, count=action.count, speed=speed)
            clicked_target_out = action.target
        elif isinstance(action, DoubleClickAction):
            assert x is not None and y is not None
            await self.bridge.click(x, y, button="left", count=2, speed=speed)
            clicked_target_out = action.target
        elif isinstance(action, RightClickAction):
            assert x is not None and y is not None
            await self.bridge.click(x, y, button="right", count=1, speed=speed)
            clicked_target_out = action.target
        elif isinstance(action, DragAction):
            assert from_xy is not None and to_xy is not None
            await self.bridge.drag(from_xy[0], from_xy[1], to_xy[0], to_xy[1], speed=speed)
        elif isinstance(action, ScrollAction):
            assert x is not None and y is not None
            amt = float(action.amount)
            if action.direction == "down":
                dx, dy = 0.0, -amt
            elif action.direction == "up":
                dx, dy = 0.0, amt
            elif action.direction == "left":
                dx, dy = -amt, 0.0
            else:
                dx, dy = amt, 0.0
            await self.bridge.scroll(x, y, dx, dy)
        elif isinstance(action, TypeTextAction):
            if need_focus_click and x is not None and y is not None:
                await self.bridge.click(x, y, button="left", count=1, speed=speed)
            await self.bridge.type_text(action.text)
            if action.press_enter:
                await self.bridge.key_combo(["return"])
            clicked_target_out = action.target or last_clicked_target
        elif isinstance(action, KeyComboAction):
            await self.bridge.key_combo(action.keys)
        elif isinstance(action, OpenAppAction):
            await self.bridge.open_app(action.name)
            status_label = f"Opened {action.name}"
        elif isinstance(action, WaitAction):
            aborted_wait = await self._sleep_abortable(action.seconds)
            if aborted_wait:
                dispatch_ms += (time.perf_counter() - t_d0) * 1000.0
                return {
                    "executed": False,
                    "aborted": True,
                    "blocked": False,
                    "done": False,
                    "grounding_ms": grounding_ms,
                    "ax_safety_ms": ax_safety_ms,
                    "dispatch_ms": dispatch_ms,
                    "cache_hit": cache_hit,
                    "clicked_target": last_clicked_target,
                }
        elif isinstance(action, AnnotateAction):
            if target_bbox is not None:
                self._annotations.append({"bbox": list(target_bbox), "text": action.text})
            status_label = action.text or f"Annotated {action.target or ''}".strip()
        elif isinstance(action, SpeakStatusAction):
            status_label = action.message

        dispatch_ms += (time.perf_counter() - t_d0) * 1000.0
        actions_out.append(action)

        elapsed_ms = (time.perf_counter() - turn_start_t) * 1000.0
        await self._update_hud(
            status=status_label,
            transcript=instruction,
            target_bbox=target_bbox,
            click_point=click_pt,
            latency_ms=elapsed_ms,
            safety_countdown=None,
        )
        return {
            "executed": True,
            "aborted": False,
            "blocked": False,
            "done": False,
            "grounding_ms": grounding_ms,
            "ax_safety_ms": ax_safety_ms,
            "dispatch_ms": dispatch_ms,
            "cache_hit": cache_hit,
            "clicked_target": clicked_target_out,
        }

    async def _run_turn(
        self,
        instruction: str,
        *,
        path_override: str | None = None,
        initial_actions: Sequence[Action] | None = None,
        precomputed_grounding: GroundingResult | None = None,
        speculative_hit: bool = False,
        post_eou_ms: float | None = None,
        post_eou_start_t: float | None = None,
        clear_override: bool = True,
    ) -> SessionTurnResult:
        t_start = time.perf_counter()
        if not self._started:
            latest = await self.bridge.latest_frame()
            if latest is None:
                await self.start()
            else:
                self.bridge.set_frame_callback(self._on_frame)
                self.bridge.set_interrupt_callback(self._on_interrupt)
                self.bridge.set_audio_callback(self._on_audio_pcm)
                self._latest_frame = latest

        if clear_override:
            self.abort_event.clear()
            self._human_interrupt_received = False
            await self.bridge.clear_human_override()

        actions_executed: list[Action] = []
        groundings: list[GroundingResult] = []
        safety_blocked: list[SafetyVerdict] = []
        total_grounding_ms = 0.0
        total_ax_safety_ms = 0.0
        total_dispatch_ms = 0.0
        any_cache_hit = (
            bool(precomputed_grounding.timings_ms.cache_hit)
            if precomputed_grounding is not None
            else False
        )
        aborted = False
        blocked = False
        message = ""
        path = path_override or "system1_fast"

        await self._update_hud(status="Thinking...", transcript=instruction)

        if initial_actions is not None:
            plan_actions = list(initial_actions)
            last_clicked: str | None = None
            for idx, action in enumerate(plan_actions):
                use_precomputed = precomputed_grounding if idx == 0 else None
                res = await self._execute_single_action(
                    action,
                    instruction=instruction,
                    turn_start_t=t_start,
                    actions_out=actions_executed,
                    groundings_out=groundings,
                    safety_blocked_out=safety_blocked,
                    precomputed_grounding=use_precomputed,
                    last_clicked_target=last_clicked,
                )
                total_grounding_ms += res["grounding_ms"]
                total_ax_safety_ms += res["ax_safety_ms"]
                total_dispatch_ms += res["dispatch_ms"]
                any_cache_hit = any_cache_hit or res["cache_hit"]
                last_clicked = res["clicked_target"]
                if res["aborted"]:
                    aborted = True
                    message = "Interrupted"
                    break
                if res["blocked"]:
                    blocked = True
                    message = safety_blocked[-1].reason if safety_blocked else "Blocked by safety gate"
                    break
                if res["done"]:
                    message = str(res.get("done_message", "Done"))
                    break
        else:
            ax_snap = await self.bridge.ax_snapshot()
            fast_plan = self._fast_path.parse(instruction, ax_snapshot=ax_snap)
            if fast_plan is not None:
                path = path_override or str(fast_plan.source)
                last_clicked = None
                for idx, action in enumerate(fast_plan.actions):
                    use_precomputed = precomputed_grounding if idx == 0 else None
                    res = await self._execute_single_action(
                        action,
                        instruction=instruction,
                        turn_start_t=t_start,
                        actions_out=actions_executed,
                        groundings_out=groundings,
                        safety_blocked_out=safety_blocked,
                        precomputed_grounding=use_precomputed,
                        last_clicked_target=last_clicked,
                    )
                    total_grounding_ms += res["grounding_ms"]
                    total_ax_safety_ms += res["ax_safety_ms"]
                    total_dispatch_ms += res["dispatch_ms"]
                    any_cache_hit = any_cache_hit or res["cache_hit"]
                    last_clicked = res["clicked_target"]
                    if res["aborted"]:
                        aborted = True
                        message = "Interrupted"
                        break
                    if res["blocked"]:
                        blocked = True
                        message = (
                            safety_blocked[-1].reason if safety_blocked else "Blocked by safety gate"
                        )
                        break
                    if res["done"]:
                        message = str(res.get("done_message", "Done"))
                        break
            elif self.planner is not None:
                path = path_override or "system2_llm"
                context = RollingContext(max_history_turns=self.config.planner.max_history_turns)
                current_goal = instruction
                steering_notes: list[str] = []
                done_flag = False

                for _step in range(self.config.planner.max_steps):
                    if await self._check_aborted():
                        aborted = True
                        message = "Interrupted"
                        break

                    drained = self._drain_steering_queue()
                    if drained:
                        for note in drained:
                            if self._fast_path.is_interrupt_or_cancel(note):
                                self.interrupt()
                                aborted = True
                                message = "Interrupted"
                                break
                            steering_notes.append(note)
                        if aborted:
                            break

                    frame = await self._ensure_frame()
                    step_ax = await self.bridge.ax_snapshot()
                    delta: ScreenDelta = context.record_frame(frame, step_ax)

                    raw_plan = await _maybe_await(
                        _call_with_accepted_kwargs(
                            self.planner.plan_next,
                            {
                                "goal": current_goal,
                                "instruction": current_goal,
                                "task": current_goal,
                                "frame": frame,
                                "image": frame.image,
                                "ax_snapshot": step_ax,
                                "context": context,
                                "delta": delta,
                                "steering_notes": list(steering_notes),
                                "steering": list(steering_notes),
                            },
                        )
                    )

                    if isinstance(raw_plan, AsyncIterator):
                        planned_actions = [item async for item in raw_plan]
                        plan_done = False
                        plan_source = "system2_llm"
                    else:
                        planned_actions, plan_done, plan_source = _normalize_actions_output(raw_plan)

                    if not planned_actions:
                        if plan_done:
                            done_flag = True
                            message = "Done"
                        break

                    last_clicked = None
                    for action in planned_actions:
                        if await self._check_aborted():
                            aborted = True
                            message = "Interrupted"
                            break
                        res = await self._execute_single_action(
                            action,
                            instruction=current_goal,
                            turn_start_t=t_start,
                            actions_out=actions_executed,
                            groundings_out=groundings,
                            safety_blocked_out=safety_blocked,
                            last_clicked_target=last_clicked,
                        )
                        total_grounding_ms += res["grounding_ms"]
                        total_ax_safety_ms += res["ax_safety_ms"]
                        total_dispatch_ms += res["dispatch_ms"]
                        any_cache_hit = any_cache_hit or res["cache_hit"]
                        last_clicked = res["clicked_target"]
                        if res["executed"]:
                            context.record_action(action, outcome="executed", source=plan_source)
                        if res["aborted"]:
                            aborted = True
                            message = "Interrupted"
                            break
                        if res["blocked"]:
                            blocked = True
                            context.record_action(action, outcome="blocked", source=plan_source)
                            message = (
                                safety_blocked[-1].reason
                                if safety_blocked
                                else "Blocked by safety gate"
                            )
                            break
                        if res["done"]:
                            done_flag = True
                            message = str(res.get("done_message", "Done"))
                            break

                    if aborted or blocked or done_flag or plan_done:
                        break
                    await asyncio.sleep(0)
            else:
                message = f"No fast-path match and no planner configured for: {instruction}"
                total_ms = (time.perf_counter() - t_start) * 1000.0
                measured_eou = (
                    (time.perf_counter() - post_eou_start_t) * 1000.0
                    if post_eou_start_t is not None
                    else 0.0
                )
                telem = TurnTelemetry(
                    instruction=instruction,
                    path=path,
                    grounding_ms=0.0,
                    ax_safety_ms=0.0,
                    dispatch_ms=0.0,
                    post_eou_ms=max(float(post_eou_ms or 0.0), measured_eou),
                    total_ms=total_ms,
                    cache_hit=any_cache_hit,
                    speculative_hit=speculative_hit,
                    aborted=False,
                )
                self.telemetry.record(telem)
                result = SessionTurnResult(
                    success=False,
                    aborted_by_human=False,
                    steps_executed=0,
                    actions=[],
                    groundings=[],
                    safety_blocked=[],
                    telemetry=telem,
                    message=message,
                )
                self.last_turn_result = result
                return result

        total_ms = (time.perf_counter() - t_start) * 1000.0
        measured_eou = (
            (time.perf_counter() - post_eou_start_t) * 1000.0
            if post_eou_start_t is not None
            else 0.0
        )
        final_eou_ms = max(float(post_eou_ms or 0.0), measured_eou)
        aborted_by_human = bool(
            aborted and (self._human_interrupt_received or await self.bridge.is_human_overridden())
        )
        success = (not aborted) and (not blocked)
        if not message:
            message = "Completed" if success else "Failed"

        telem = TurnTelemetry(
            instruction=instruction,
            path=path,
            grounding_ms=total_grounding_ms,
            ax_safety_ms=total_ax_safety_ms,
            dispatch_ms=total_dispatch_ms,
            post_eou_ms=final_eou_ms,
            total_ms=total_ms,
            cache_hit=any_cache_hit,
            speculative_hit=speculative_hit,
            aborted=aborted,
        )
        self.telemetry.record(telem)

        if aborted:
            await self._update_hud(status="Interrupted", transcript=instruction, latency_ms=total_ms)

        result = SessionTurnResult(
            success=success,
            aborted_by_human=aborted_by_human,
            steps_executed=len(actions_executed),
            actions=actions_executed,
            groundings=groundings,
            safety_blocked=safety_blocked,
            telemetry=telem,
            message=message,
        )
        self.last_turn_result = result
        return result

    async def execute_text(self, instruction: str) -> SessionTurnResult:
        t0 = time.perf_counter()
        if self._fast_path.is_interrupt_or_cancel(instruction):
            self.interrupt()
            total_ms = (time.perf_counter() - t0) * 1000.0
            telem = TurnTelemetry(
                instruction=instruction,
                path="interrupt",
                total_ms=total_ms,
                aborted=True,
            )
            self.telemetry.record(telem)
            await self._update_hud(status="Interrupted", transcript=instruction, latency_ms=total_ms)
            result = SessionTurnResult(
                success=True,
                aborted_by_human=False,
                steps_executed=0,
                actions=[],
                groundings=[],
                safety_blocked=[],
                telemetry=telem,
                message="Interrupted",
            )
            self.last_turn_result = result
            return result

        async with self._exec_lock:
            return await self._run_turn(instruction, clear_override=True)

    async def _invoke_asr_chunk(
        self,
        samples: np.ndarray,
        sample_rate: int,
    ) -> list[TranscriptEvent]:
        assert self.asr is not None
        for method_name in (
            "feed_audio",
            "process_audio",
            "process_chunk",
            "feed",
            "push_audio",
            "accept_audio",
            "transcribe_chunk",
            "push",
        ):
            fn = getattr(self.asr, method_name, None)
            if callable(fn):
                raw = await _maybe_await(
                    _call_with_accepted_kwargs(
                        fn,
                        {
                            "samples": samples,
                            "audio": samples,
                            "pcm": samples,
                            "chunk": samples,
                            "sample_rate": sample_rate,
                            "sr": sample_rate,
                        },
                    )
                )
                return _normalize_transcript_events(raw)
        return []

    async def _invoke_asr_flush(self) -> list[TranscriptEvent]:
        assert self.asr is not None
        for method_name in ("flush", "finalize", "finish", "end_utterance"):
            fn = getattr(self.asr, method_name, None)
            if callable(fn):
                raw = await _maybe_await(fn())
                return _normalize_transcript_events(raw)
        return []

    async def _invoke_controller_event(
        self,
        event: TranscriptEvent,
        frame: CapturedFrame | None,
        ax_snapshot: AXSnapshot | None,
    ) -> list[VoiceDecision]:
        assert self._voice_controller is not None
        for method_name in (
            "on_transcript_event",
            "on_transcript",
            "process_transcript",
            "handle_transcript",
            "feed",
            "update",
            "process_event",
            "process",
        ):
            fn = getattr(self._voice_controller, method_name, None)
            if callable(fn):
                raw = await _maybe_await(
                    _call_with_accepted_kwargs(
                        fn,
                        {
                            "event": event,
                            "transcript_event": event,
                            "transcript": event,
                            "frame": frame,
                            "image": frame.image if frame is not None else None,
                            "ax_snapshot": ax_snapshot,
                        },
                    )
                )
                return _normalize_voice_decisions(raw)
        return []

    async def _handle_voice_decisions(
        self,
        decisions: Sequence[VoiceDecision],
        *,
        post_eou_start_t: float | None = None,
    ) -> None:
        for decision in decisions:
            if _is_decision_interrupt(decision):
                self._speculative_hit_ready = False
                self.interrupt()
                await self._update_hud(
                    status="Interrupted",
                    transcript=_extract_decision_transcript(decision),
                )
                continue

            if _is_decision_steer(decision):
                steer_text = _extract_decision_transcript(decision)
                if steer_text:
                    self.steer(steer_text)
                continue

            kind = str(getattr(decision, "kind", "")).lower()
            if kind in ("speculative_ready", "reground"):
                self._speculative_hit_ready = getattr(decision, "grounding", None) is not None
                self._pending_voice_decisions.append(decision)
                continue

            if not _is_decision_committed(decision):
                continue

            grounding = getattr(decision, "grounding", None)
            spec_hit = self._speculative_hit_ready and (grounding is not None)
            self._speculative_hit_ready = False
            self._pending_voice_decisions.clear()

            transcript = _extract_decision_transcript(decision)
            actions = _extract_decision_actions(decision)
            eou_start = post_eou_start_t if post_eou_start_t is not None else time.perf_counter()
            decision_eou_ms = float(getattr(decision, "post_eou_ms", 0.0) or 0.0)

            async with self._exec_lock:
                await self._run_turn(
                    transcript or "voice command",
                    path_override="voice",
                    initial_actions=actions if actions else None,
                    precomputed_grounding=grounding,
                    speculative_hit=spec_hit,
                    post_eou_ms=decision_eou_ms,
                    post_eou_start_t=eou_start,
                    clear_override=True,
                )

    async def process_audio_chunk(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[VoiceDecision]:
        await self._ensure_voice_pipeline()
        assert self._audio_ring is not None
        assert self._vad is not None
        assert self._voice_controller is not None

        pcm = np.ascontiguousarray(np.asarray(samples, dtype=np.float32)).reshape(-1)
        self._audio_ring.push(pcm)
        vad_state = self._vad.process(pcm)

        events = await self._invoke_asr_chunk(pcm, int(sample_rate))
        vad_eou = bool(getattr(vad_state, "end_of_utterance", False))
        has_final = any(
            bool(getattr(ev, "is_final", False) or getattr(ev, "is_eou", False))
            for ev in events
        )
        if vad_eou and not has_final:
            events.extend(await self._invoke_asr_flush())

        frame = self._latest_frame or await self.bridge.latest_frame()
        ax_snap = await self.bridge.ax_snapshot()

        all_decisions: list[VoiceDecision] = []
        for event in events:
            is_final = bool(getattr(event, "is_final", False) or getattr(event, "is_eou", False))
            t_eou = time.perf_counter() if (is_final or vad_eou) else None
            decisions = await self._invoke_controller_event(event, frame, ax_snap)
            if decisions:
                all_decisions.extend(decisions)
                for decision in decisions:
                    ev_text = str(getattr(event, "text", "") or "")
                    if (
                        ev_text
                        and str(getattr(decision, "kind", "")).lower() == "none"
                        and self._voice_controller.state.speculative_result is None
                        and not self._voice_controller.state.cancelled
                    ):
                        await self._update_hud(status="Listening...", transcript=ev_text)
                await self._handle_voice_decisions(decisions, post_eou_start_t=t_eou)

        return all_decisions

    async def flush_audio(self) -> VoiceDecision | None:
        await self._ensure_voice_pipeline()
        t_eou = time.perf_counter()
        events = await self._invoke_asr_flush()
        frame = self._latest_frame or await self.bridge.latest_frame()
        ax_snap = await self.bridge.ax_snapshot()

        committed_decision: VoiceDecision | None = None
        last_decision: VoiceDecision | None = None

        for event in events:
            decisions = await self._invoke_controller_event(event, frame, ax_snap)
            if decisions:
                last_decision = decisions[-1]
                for d in decisions:
                    if _is_decision_committed(d):
                        committed_decision = d
                await self._handle_voice_decisions(decisions, post_eou_start_t=t_eou)

        return committed_decision or last_decision


__all__ = [
    "ClickroundSession",
    "SessionTurnResult",
    "SimulatedGroundingBackend",
]
