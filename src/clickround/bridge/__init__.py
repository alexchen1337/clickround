"""Desktop bridge abstractions, native/fallback macOS drivers, and headless simulator."""

from __future__ import annotations

import sys

from clickround.bridge.base import (
    AudioCallback,
    AXElement,
    AXSnapshot,
    BridgeError,
    CapturedFrame,
    DesktopBridge,
    FrameCallback,
    HumanInterruptEvent,
    InterruptCallback,
    OverlaySpec,
)
from clickround.bridge.macos_fallback import MacOSFallbackBridge
from clickround.bridge.macos_native import MacOSNativeBridge, find_native_binary
from clickround.bridge.simulated import SimulatedDesktopBridge
from clickround.config import DaemonConfig


def create_desktop_bridge(
    config: DaemonConfig | None = None,
    *,
    simulated: bool = False,
) -> DesktopBridge:
    """Instantiate the appropriate ``DesktopBridge`` for the current platform."""
    cfg = config or DaemonConfig()
    if simulated:
        return SimulatedDesktopBridge(
            width=cfg.capture_width,
            height=cfg.capture_height,
            fps=cfg.fps,
        )
    if sys.platform == "darwin":
        if find_native_binary() is not None:
            return MacOSNativeBridge(cfg)
        return MacOSFallbackBridge(cfg)
    raise BridgeError(
        f"Native macOS desktop bridge is unavailable on {sys.platform!r}; pass simulated=True"
    )


create_bridge = create_desktop_bridge

__all__ = [
    "AXElement",
    "AXSnapshot",
    "AudioCallback",
    "BridgeError",
    "CapturedFrame",
    "DesktopBridge",
    "FrameCallback",
    "HumanInterruptEvent",
    "InterruptCallback",
    "MacOSFallbackBridge",
    "MacOSNativeBridge",
    "OverlaySpec",
    "SimulatedDesktopBridge",
    "create_bridge",
    "create_desktop_bridge",
    "find_native_binary",
]
