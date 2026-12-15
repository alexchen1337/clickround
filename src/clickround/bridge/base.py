"""Abstract desktop bridge interface and shared IPC payload dataclasses."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass(slots=True)
class CapturedFrame:
    """Captured desktop frame with logical/pixel geometry and change metadata."""

    image: Image.Image
    frame_hash: int
    timestamp_ns: int
    logical_size: tuple[int, int]
    pixel_size: tuple[int, int]
    dirty_tile_count: int = 0
    total_tile_count: int = 0
    display_origin: tuple[int, int] = (0, 0)


@dataclass(slots=True)
class AXElement:
    """Normalized macOS Accessibility element descriptor."""

    role: str
    title: str = ""
    label: str = ""
    value: str | None = None
    enabled: bool = True
    focused: bool = False
    bbox: tuple[float, float, float, float] | None = None
    app_name: str = ""
    pid: int = 0

    @property
    def center(self) -> tuple[float, float] | None:
        if self.bbox is None:
            return None
        x0, y0, x1, y1 = self.bbox
        return ((x0 + x1) * 0.5, (y0 + y1) * 0.5)


@dataclass(slots=True)
class AXSnapshot:
    """Accessibility tree snapshot for the active application window."""

    app_name: str = ""
    pid: int = 0
    window_title: str = ""
    elements: list[AXElement] = field(default_factory=list)


@dataclass(slots=True)
class OverlaySpec:
    """HUD overlay state rendered over the desktop by the native daemon."""

    active: bool = True
    status: str = ""
    transcript: str = ""
    target_bbox: tuple[float, float, float, float] | None = None
    click_point: tuple[float, float] | None = None
    latency_ms: float | None = None
    safety_countdown: dict[str, Any] | None = None
    annotations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "status": self.status,
            "transcript": self.transcript,
            "target_bbox": list(self.target_bbox) if self.target_bbox is not None else None,
            "click_point": list(self.click_point) if self.click_point is not None else None,
            "latency_ms": self.latency_ms,
            "safety_countdown": self.safety_countdown,
            "annotations": self.annotations,
        }


@dataclass(slots=True)
class HumanInterruptEvent:
    """Event emitted when physical user input preempts agent control."""

    reason: str
    x: float
    y: float
    timestamp_ns: int


FrameCallback = Callable[[CapturedFrame], Awaitable[None] | None]
AudioCallback = Callable[[int, int, np.ndarray], Awaitable[None] | None]
InterruptCallback = Callable[[HumanInterruptEvent], Awaitable[None] | None]


class BridgeError(RuntimeError):
    """Raised when a desktop bridge command or transport fails."""


async def invoke_callback(cb: Callable[..., Any] | None, *args: Any) -> None:
    """Invoke a sync or async bridge callback if registered."""
    if cb is None:
        return
    res = cb(*args)
    if inspect.isawaitable(res):
        await res


def clamp_unit(value: float) -> float:
    """Clamp a coordinate to normalized [0.0, 1.0] bounds."""
    return max(0.0, min(1.0, float(value)))


class DesktopBridge(ABC):
    """Unified async interface for screen capture, input, AX, audio, and HUD control."""

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def doctor(self) -> dict[str, Any]: ...

    @abstractmethod
    async def start_stream(
        self,
        fps: int = 15,
        width: int = 1280,
        height: int = 800,
    ) -> None: ...

    @abstractmethod
    async def stop_stream(self) -> None: ...

    @abstractmethod
    async def latest_frame(self) -> CapturedFrame | None: ...

    @abstractmethod
    async def wait_for_frame(self, timeout_s: float = 1.0) -> CapturedFrame | None: ...

    @abstractmethod
    async def click(
        self,
        x: float,
        y: float,
        button: str = "left",
        count: int = 1,
        speed: str = "fast",
    ) -> None: ...

    @abstractmethod
    async def move(self, x: float, y: float, speed: str = "fast") -> None: ...

    @abstractmethod
    async def drag(
        self,
        from_x: float,
        from_y: float,
        to_x: float,
        to_y: float,
        speed: str = "fast",
    ) -> None: ...

    @abstractmethod
    async def scroll(self, x: float, y: float, dx: float, dy: float) -> None: ...

    @abstractmethod
    async def type_text(self, text: str, interval_ms: float = 0.0) -> None: ...

    @abstractmethod
    async def key_combo(self, keys: Sequence[str]) -> None: ...

    @abstractmethod
    async def open_app(self, name: str) -> None: ...

    @abstractmethod
    async def ax_hit_test(self, x: float, y: float) -> AXElement | None: ...

    @abstractmethod
    async def ax_snapshot(
        self,
        max_depth: int = 5,
        max_nodes: int = 120,
        timeout_ms: int = 15,
    ) -> AXSnapshot: ...

    @abstractmethod
    async def set_overlay(self, spec: OverlaySpec) -> None: ...

    @abstractmethod
    async def start_audio(self, sample_rate: int = 16000, chunk_ms: int = 20) -> None: ...

    @abstractmethod
    async def stop_audio(self) -> None: ...

    @abstractmethod
    async def clear_human_override(self) -> None: ...

    @abstractmethod
    async def is_human_overridden(self) -> bool: ...

    @abstractmethod
    def set_frame_callback(self, cb: FrameCallback | None) -> None: ...

    @abstractmethod
    def set_audio_callback(self, cb: AudioCallback | None) -> None: ...

    @abstractmethod
    def set_interrupt_callback(self, cb: InterruptCallback | None) -> None: ...
