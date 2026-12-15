"""Fallback macOS bridge using lazy PyObjC Quartz/AX and ``screencapture`` CLI."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib
import math
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from clickround.bridge.base import (
    AudioCallback,
    AXElement,
    AXSnapshot,
    BridgeError,
    CapturedFrame,
    DesktopBridge,
    FrameCallback,
    InterruptCallback,
    OverlaySpec,
    clamp_unit,
    invoke_callback,
)
from clickround.config import DaemonConfig
from clickround.protocol import CLICKROUND_EVENT_MAGIC

_KEYCODE_MAP: dict[str, int] = {
    "return": 36,
    "enter": 36,
    "tab": 48,
    "space": 49,
    "delete": 51,
    "backspace": 51,
    "escape": 53,
    "esc": 53,
    "left": 123,
    "right": 124,
    "down": 125,
    "up": 126,
    "a": 0,
    "s": 1,
    "d": 2,
    "f": 3,
    "h": 4,
    "g": 5,
    "z": 6,
    "x": 7,
    "c": 8,
    "v": 9,
    "b": 11,
    "q": 12,
    "w": 13,
    "e": 14,
    "r": 15,
    "y": 16,
    "t": 17,
    "1": 18,
    "2": 19,
    "3": 20,
    "4": 21,
    "6": 22,
    "5": 23,
    "9": 25,
    "7": 26,
    "8": 28,
    "0": 29,
    "o": 31,
    "u": 32,
    "i": 34,
    "p": 35,
    "l": 37,
    "j": 38,
    "k": 40,
    "n": 45,
    "m": 46,
}


def _lazy_import(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _hash_rgb(image: Image.Image) -> int:
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(f"{image.width}x{image.height}:{image.mode}:".encode("ascii"))
    hasher.update(image.tobytes())
    return int.from_bytes(hasher.digest(), "little") & ((1 << 63) - 1)


def _compute_tile_diff(
    prev: np.ndarray | None,
    curr: np.ndarray,
    tile_size: int = 32,
) -> tuple[int, int]:
    h, w = curr.shape[:2]
    cols = math.ceil(w / tile_size)
    rows = math.ceil(h / tile_size)
    total = rows * cols
    if prev is None or prev.shape != curr.shape:
        return total, total
    dirty = 0
    for r in range(rows):
        y0 = r * tile_size
        y1 = min(h, y0 + tile_size)
        for c in range(cols):
            x0 = c * tile_size
            x1 = min(w, x0 + tile_size)
            if not np.array_equal(prev[y0:y1, x0:x1], curr[y0:y1, x0:x1]):
                dirty += 1
    return dirty, total


class MacOSFallbackBridge(DesktopBridge):
    """Pure-Python macOS bridge when ``clickround-mac`` is unavailable."""

    def __init__(self, config: DaemonConfig | None = None) -> None:
        self.config = config or DaemonConfig()
        self._connected = False
        self._streaming = False
        self._stream_task: asyncio.Task[None] | None = None
        self._latest_frame: CapturedFrame | None = None
        self._prev_rgb: np.ndarray | None = None
        self._frame_cond = asyncio.Condition()

        self._logical_origin: tuple[float, float] = (0.0, 0.0)
        self._logical_size: tuple[int, int] = (
            self.config.capture_width,
            self.config.capture_height,
        )
        self._overlay: OverlaySpec | None = None
        self._human_overridden = False
        self._audio_stream: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None

        self._frame_cb: FrameCallback | None = None
        self._audio_cb: AudioCallback | None = None
        self._interrupt_cb: InterruptCallback | None = None

    async def connect(self) -> None:
        if sys.platform != "darwin":
            raise BridgeError("MacOSFallbackBridge requires macOS (use simulated=True on Linux)")
        self._loop = asyncio.get_running_loop()
        self._refresh_display_bounds()
        self._connected = True

    async def close(self) -> None:
        await self.stop_stream()
        await self.stop_audio()
        self._connected = False

    def _refresh_display_bounds(self) -> None:
        quartz = _lazy_import("Quartz")
        if quartz is None:
            return
        did = quartz.CGMainDisplayID()
        bounds = quartz.CGDisplayBounds(did)
        self._logical_origin = (float(bounds.origin.x), float(bounds.origin.y))
        self._logical_size = (max(1, int(bounds.size.width)), max(1, int(bounds.size.height)))

    def _to_screen_point(self, x: float, y: float) -> tuple[float, float]:
        nx = clamp_unit(x)
        ny = clamp_unit(y)
        ox, oy = self._logical_origin
        lw, lh = self._logical_size
        return (ox + nx * float(lw), oy + ny * float(lh))

    async def doctor(self) -> dict[str, Any]:
        quartz = _lazy_import("Quartz")
        ax_mod = _lazy_import("ApplicationServices")
        trusted = False
        if ax_mod is not None and hasattr(ax_mod, "AXIsProcessTrusted"):
            with contextlib.suppress(Exception):
                trusted = bool(ax_mod.AXIsProcessTrusted())
        return {
            "platform": sys.platform,
            "bridge": "macos_fallback",
            "quartz_available": quartz is not None,
            "ax_available": ax_mod is not None,
            "screencapture_path": shutil.which("screencapture"),
            "accessibility_trusted": trusted,
        }

    def _capture_sync(self, width: int, height: int) -> CapturedFrame | None:
        self._refresh_display_bounds()
        image: Image.Image | None = None
        quartz = _lazy_import("Quartz")
        if quartz is not None:
            cg_img = quartz.CGDisplayCreateImage(quartz.CGMainDisplayID())
            if cg_img is not None:
                pw = int(quartz.CGImageGetWidth(cg_img))
                ph = int(quartz.CGImageGetHeight(cg_img))
                bpr = int(quartz.CGImageGetBytesPerRow(cg_img))
                provider = quartz.CGImageGetDataProvider(cg_img)
                raw = quartz.CGDataProviderCopyData(provider)
                if raw is not None and pw > 0 and ph > 0:
                    image = Image.frombuffer(
                        "RGBA",
                        (pw, ph),
                        bytes(raw),
                        "raw",
                        "BGRA",
                        bpr,
                        1,
                    ).convert("RGB")

        if image is None:
            sc_bin = shutil.which("screencapture")
            if sc_bin is None:
                return None
            fd, tmp = tempfile.mkstemp(suffix=".png", prefix="cr_sc_")
            os.close(fd)
            try:
                import subprocess

                proc = subprocess.run([sc_bin, "-x", "-t", "png", tmp], check=False)
                if proc.returncode == 0 and Path(tmp).is_file():
                    with Image.open(tmp) as opened:
                        image = opened.convert("RGB")
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)

        if image is None:
            return None

        if width > 0 and height > 0 and image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BILINEAR)

        rgb_arr = np.asarray(image, dtype=np.uint8)
        dirty, total = _compute_tile_diff(self._prev_rgb, rgb_arr)
        self._prev_rgb = rgb_arr.copy()
        ox, oy = self._logical_origin
        return CapturedFrame(
            image=image,
            frame_hash=_hash_rgb(image),
            timestamp_ns=time.monotonic_ns(),
            logical_size=self._logical_size,
            pixel_size=image.size,
            dirty_tile_count=dirty,
            total_tile_count=total,
            display_origin=(int(ox), int(oy)),
        )

    async def _stream_loop(self, fps: int, width: int, height: int) -> None:
        interval = 1.0 / max(1, fps)
        while self._streaming:
            t0 = time.monotonic()
            frame = await asyncio.to_thread(self._capture_sync, width, height)
            if frame is not None:
                self._latest_frame = frame
                async with self._frame_cond:
                    self._frame_cond.notify_all()
                await invoke_callback(self._frame_cb, frame)
            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0.001, interval - elapsed))

    async def start_stream(
        self,
        fps: int = 15,
        width: int = 1280,
        height: int = 800,
    ) -> None:
        if not self._connected:
            await self.connect()
        if self._streaming:
            await self.stop_stream()
        self._streaming = True
        first = await asyncio.to_thread(self._capture_sync, width, height)
        if first is not None:
            self._latest_frame = first
            async with self._frame_cond:
                self._frame_cond.notify_all()
        self._stream_task = asyncio.create_task(self._stream_loop(fps, width, height))

    async def stop_stream(self) -> None:
        self._streaming = False
        if self._stream_task is not None:
            self._stream_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._stream_task
            self._stream_task = None

    async def latest_frame(self) -> CapturedFrame | None:
        if self._latest_frame is None and self._connected:
            frame = await asyncio.to_thread(
                self._capture_sync,
                self.config.capture_width,
                self.config.capture_height,
            )
            if frame is not None:
                self._latest_frame = frame
        return self._latest_frame

    async def wait_for_frame(self, timeout_s: float = 1.0) -> CapturedFrame | None:
        if self._latest_frame is not None:
            return self._latest_frame
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, float(timeout_s))
        async with self._frame_cond:
            while self._latest_frame is None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return None
                try:
                    await asyncio.wait_for(self._frame_cond.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    return None
            return self._latest_frame

    def _require_quartz(self) -> Any:
        quartz = _lazy_import("Quartz")
        if quartz is None:
            raise BridgeError("PyObjC Quartz is not installed")
        return quartz

    def _post_mouse_event(
        self,
        quartz: Any,
        event_type: int,
        pt: tuple[float, float],
        button: int,
        click_state: int = 1,
    ) -> None:
        ev = quartz.CGEventCreateMouseEvent(None, event_type, pt, button)
        quartz.CGEventSetIntegerValueField(ev, quartz.kCGEventMouseEventClickState, click_state)
        quartz.CGEventSetIntegerValueField(ev, quartz.kCGEventSourceUserData, CLICKROUND_EVENT_MAGIC)
        quartz.CGEventPost(quartz.kCGHIDEventTap, ev)

    async def click(
        self,
        x: float,
        y: float,
        button: str = "left",
        count: int = 1,
        speed: str = "fast",
    ) -> None:
        if self._human_overridden:
            raise BridgeError("Human override is active")
        quartz = self._require_quartz()
        pt = self._to_screen_point(x, y)
        if button == "right":
            btn = quartz.kCGMouseButtonRight
            down_t = quartz.kCGEventRightMouseDown
            up_t = quartz.kCGEventRightMouseUp
        else:
            btn = quartz.kCGMouseButtonLeft
            down_t = quartz.kCGEventLeftMouseDown
            up_t = quartz.kCGEventLeftMouseUp
        self._post_mouse_event(quartz, quartz.kCGEventMouseMoved, pt, btn, 0)
        for idx in range(1, max(1, count) + 1):
            self._post_mouse_event(quartz, down_t, pt, btn, idx)
            self._post_mouse_event(quartz, up_t, pt, btn, idx)

    async def move(self, x: float, y: float, speed: str = "fast") -> None:
        if self._human_overridden:
            raise BridgeError("Human override is active")
        quartz = self._require_quartz()
        pt = self._to_screen_point(x, y)
        self._post_mouse_event(quartz, quartz.kCGEventMouseMoved, pt, quartz.kCGMouseButtonLeft, 0)

    async def drag(
        self,
        from_x: float,
        from_y: float,
        to_x: float,
        to_y: float,
        speed: str = "fast",
    ) -> None:
        if self._human_overridden:
            raise BridgeError("Human override is active")
        quartz = self._require_quartz()
        p0 = self._to_screen_point(from_x, from_y)
        p1 = self._to_screen_point(to_x, to_y)
        btn = quartz.kCGMouseButtonLeft
        self._post_mouse_event(quartz, quartz.kCGEventLeftMouseDown, p0, btn, 1)
        steps = 1 if speed == "instant" else 8
        for i in range(1, steps + 1):
            t = i / steps
            px = p0[0] + (p1[0] - p0[0]) * t
            py = p0[1] + (p1[1] - p0[1]) * t
            self._post_mouse_event(quartz, quartz.kCGEventLeftMouseDragged, (px, py), btn, 1)
            if steps > 1:
                await asyncio.sleep(0.005)
        self._post_mouse_event(quartz, quartz.kCGEventLeftMouseUp, p1, btn, 1)

    async def scroll(self, x: float, y: float, dx: float, dy: float) -> None:
        if self._human_overridden:
            raise BridgeError("Human override is active")
        quartz = self._require_quartz()
        pt = self._to_screen_point(x, y)
        self._post_mouse_event(quartz, quartz.kCGEventMouseMoved, pt, quartz.kCGMouseButtonLeft, 0)
        ev = quartz.CGEventCreateScrollWheelEvent(
            None,
            quartz.kCGScrollEventUnitPixel,
            2,
            int(round(dy * 20)),
            int(round(dx * 20)),
        )
        quartz.CGEventSetIntegerValueField(ev, quartz.kCGEventSourceUserData, CLICKROUND_EVENT_MAGIC)
        quartz.CGEventPost(quartz.kCGHIDEventTap, ev)

    async def type_text(self, text: str, interval_ms: float = 0.0) -> None:
        if self._human_overridden:
            raise BridgeError("Human override is active")
        quartz = self._require_quartz()
        delay = max(0.0, float(interval_ms) / 1000.0)
        for ch in text:
            down = quartz.CGEventCreateKeyboardEvent(None, 0, True)
            quartz.CGEventKeyboardSetUnicodeString(down, len(ch), ch)
            quartz.CGEventSetIntegerValueField(
                down, quartz.kCGEventSourceUserData, CLICKROUND_EVENT_MAGIC
            )
            quartz.CGEventPost(quartz.kCGHIDEventTap, down)

            up = quartz.CGEventCreateKeyboardEvent(None, 0, False)
            quartz.CGEventKeyboardSetUnicodeString(up, len(ch), ch)
            quartz.CGEventSetIntegerValueField(
                up, quartz.kCGEventSourceUserData, CLICKROUND_EVENT_MAGIC
            )
            quartz.CGEventPost(quartz.kCGHIDEventTap, up)
            if delay > 0:
                await asyncio.sleep(delay)

    async def key_combo(self, keys: Sequence[str]) -> None:
        if self._human_overridden:
            raise BridgeError("Human override is active")
        quartz = self._require_quartz()
        flags = 0
        key_code = None
        for key in keys:
            low = key.lower()
            if low in ("cmd", "command", "super"):
                flags |= quartz.kCGEventFlagMaskCommand
            elif low in ("shift",):
                flags |= quartz.kCGEventFlagMaskShift
            elif low in ("alt", "option"):
                flags |= quartz.kCGEventFlagMaskAlternate
            elif low in ("ctrl", "control"):
                flags |= quartz.kCGEventFlagMaskControl
            elif low in _KEYCODE_MAP:
                key_code = _KEYCODE_MAP[low]
        if key_code is None:
            return
        for down in (True, False):
            ev = quartz.CGEventCreateKeyboardEvent(None, key_code, down)
            if flags:
                quartz.CGEventSetFlags(ev, flags)
            quartz.CGEventSetIntegerValueField(
                ev, quartz.kCGEventSourceUserData, CLICKROUND_EVENT_MAGIC
            )
            quartz.CGEventPost(quartz.kCGHIDEventTap, ev)

    async def open_app(self, name: str) -> None:
        proc = await asyncio.create_subprocess_exec("open", "-a", name)
        rc = await proc.wait()
        if rc != 0:
            raise BridgeError(f"Failed to launch application {name!r} (exit={rc})")

    async def ax_hit_test(self, x: float, y: float) -> AXElement | None:
        ax_mod = _lazy_import("ApplicationServices")
        if ax_mod is None:
            return None
        pt = self._to_screen_point(x, y)
        sys_wide = ax_mod.AXUIElementCreateSystemWide()
        err, elem = ax_mod.AXUIElementCopyElementAtPosition(sys_wide, pt[0], pt[1], None)
        if err != 0 or elem is None:
            return None
        return self._ax_elem_to_model(ax_mod, elem)

    def _ax_attr(self, ax_mod: Any, elem: Any, attr: str) -> Any:
        err, val = ax_mod.AXUIElementCopyAttributeValue(elem, attr, None)
        return val if err == 0 else None

    def _ax_elem_to_model(self, ax_mod: Any, elem: Any) -> AXElement:
        role = str(self._ax_attr(ax_mod, elem, "AXRole") or "")
        title = str(self._ax_attr(ax_mod, elem, "AXTitle") or "")
        desc = str(self._ax_attr(ax_mod, elem, "AXDescription") or "")
        raw_val = self._ax_attr(ax_mod, elem, "AXValue")
        value = None if raw_val is None else str(raw_val)
        enabled = bool(self._ax_attr(ax_mod, elem, "AXEnabled") or True)
        focused = bool(self._ax_attr(ax_mod, elem, "AXFocused") or False)
        return AXElement(
            role=role,
            title=title,
            label=desc or title,
            value=value,
            enabled=enabled,
            focused=focused,
        )

    async def ax_snapshot(
        self,
        max_depth: int = 5,
        max_nodes: int = 120,
        timeout_ms: int = 15,
    ) -> AXSnapshot:
        ax_mod = _lazy_import("ApplicationServices")
        appkit = _lazy_import("AppKit")
        if ax_mod is None or appkit is None:
            return AXSnapshot()
        front = appkit.NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None:
            return AXSnapshot()
        pid = int(front.processIdentifier())
        app_name = str(front.localizedName() or "")
        app_elem = ax_mod.AXUIElementCreateApplication(pid)
        win = self._ax_attr(ax_mod, app_elem, "AXFocusedWindow")
        win_title = str(self._ax_attr(ax_mod, win, "AXTitle") or "") if win is not None else ""
        elements: list[AXElement] = []
        deadline = time.monotonic() + (timeout_ms / 1000.0)

        def walk(node: Any, depth: int) -> None:
            if len(elements) >= max_nodes or depth > max_depth or time.monotonic() > deadline:
                return
            model = self._ax_elem_to_model(ax_mod, node)
            model.app_name = app_name
            model.pid = pid
            elements.append(model)
            children = self._ax_attr(ax_mod, node, "AXChildren")
            if children:
                for child in children:
                    if len(elements) >= max_nodes or time.monotonic() > deadline:
                        break
                    walk(child, depth + 1)

        root = win if win is not None else app_elem
        walk(root, 0)
        return AXSnapshot(app_name=app_name, pid=pid, window_title=win_title, elements=elements)

    async def set_overlay(self, spec: OverlaySpec) -> None:
        self._overlay = spec

    async def start_audio(self, sample_rate: int = 16000, chunk_ms: int = 20) -> None:
        sd = _lazy_import("sounddevice")
        if sd is None:
            raise BridgeError("sounddevice is required for fallback audio capture")
        await self.stop_audio()
        blocksize = max(1, int(sample_rate * chunk_ms / 1000))
        loop = self._loop or asyncio.get_running_loop()

        def _dispatch(ts: int, sr: int, pcm: np.ndarray) -> None:
            if self._audio_cb is not None:
                loop.create_task(invoke_callback(self._audio_cb, ts, sr, pcm))

        def _on_audio(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            samples = np.ascontiguousarray(indata[:, 0], dtype=np.float32).copy()
            ts = time.monotonic_ns()
            if self._audio_cb is not None and not loop.is_closed():
                loop.call_soon_threadsafe(_dispatch, ts, sample_rate, samples)

        self._audio_stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            callback=_on_audio,
        )
        self._audio_stream.start()

    async def stop_audio(self) -> None:
        if self._audio_stream is not None:
            with contextlib.suppress(Exception):
                self._audio_stream.stop()
                self._audio_stream.close()
            self._audio_stream = None

    async def clear_human_override(self) -> None:
        self._human_overridden = False

    async def is_human_overridden(self) -> bool:
        return self._human_overridden

    def set_frame_callback(self, cb: FrameCallback | None) -> None:
        self._frame_cb = cb

    def set_audio_callback(self, cb: AudioCallback | None) -> None:
        self._audio_cb = cb

    def set_interrupt_callback(self, cb: InterruptCallback | None) -> None:
        self._interrupt_cb = cb
