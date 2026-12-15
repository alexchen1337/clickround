"""Deterministic headless macOS desktop simulator implementing ``DesktopBridge``."""

from __future__ import annotations

import asyncio
import hashlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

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
    clamp_unit,
    invoke_callback,
)
from clickround.protocol import (
    FLAG_HUMAN_OVERRIDE,
    FLAG_STREAM_RUNNING,
    PIXEL_FORMAT_RGB888,
    SharedFrameRing,
)


@dataclass(slots=True)
class _Widget:
    widget_id: str
    role: str
    title: str
    label: str
    bbox: tuple[float, float, float, float]
    kind: str
    bg_color: tuple[int, int, int]
    fg_color: tuple[int, int, int] = (245, 247, 250)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover
        return ImageFont.load_default()


def _hash_rgb(image: Image.Image) -> int:
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(f"{image.width}x{image.height}:{image.mode}:".encode("ascii"))
    hasher.update(image.tobytes())
    return int.from_bytes(hasher.digest(), "little") & ((1 << 63) - 1)


def _tile_diff_counts(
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


def _contains(bbox: tuple[float, float, float, float], x: float, y: float) -> bool:
    x0, y0, x1, y1 = bbox
    return x0 <= x <= x1 and y0 <= y <= y1


class SimulatedDesktopBridge(DesktopBridge):
    """Deterministic headless desktop bridge for CI, grounding, and integration tests."""

    _LIST_VISIBLE_ROWS = 6
    _LIST_ITEMS = [f"Item {i:02d}: Workspace Task #{i}" for i in range(1, 17)]
    _MENU_ITEMS: dict[str, list[str]] = {
        "File": ["New", "Save", "Close"],
        "Edit": ["Copy", "Paste", "Clear"],
        "View": ["Zoom In", "Zoom Out", "Reset"],
    }

    def __init__(
        self,
        width: int = 1280,
        height: int = 800,
        *,
        fps: int = 15,
        app_name: str = "ClickroundDemo",
        window_title: str = "Clickround Workspace",
        pid: int = 4242,
        ring_path: Path | None = None,
        draw_cursor: bool = True,
        render_overlay_in_frame: bool = False,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.app_name = app_name
        self.window_title = window_title
        self.pid = int(pid)
        self._ring_path = Path(ring_path) if ring_path is not None else None
        self._draw_cursor = draw_cursor
        self._render_overlay_in_frame = render_overlay_in_frame

        self.connected = False
        self.streaming = False
        self.audio_running = False
        self.sample_rate = 16000
        self.chunk_ms = 20

        self.cursor_pos: tuple[float, float] = (0.5, 0.5)
        self.focused_id: str | None = "search"
        self.text_values: dict[str, str] = {"search": "", "message": ""}
        self._select_all_pending = False
        self.scroll_offset: float = 0.0
        self.selected_item: int | None = None
        self.active_menu: str | None = None
        self.settings_open = False
        self.status_message = "Ready"
        self.opened_apps: list[str] = [app_name]

        self.click_history: list[dict[str, Any]] = []
        self.drag_history: list[dict[str, Any]] = []
        self.scroll_history: list[dict[str, Any]] = []
        self.key_history: list[list[str]] = []
        self.submitted_values: list[dict[str, str]] = []
        self.sent_messages: list[str] = []

        self.overlay: OverlaySpec | None = None
        self.human_overridden = False
        self.last_interrupt: HumanInterruptEvent | None = None

        self._ring: SharedFrameRing | None = None
        self._latest_frame: CapturedFrame | None = None
        self._prev_rgb: np.ndarray | None = None
        self._frame_cond = asyncio.Condition()

        self._frame_cb: FrameCallback | None = None
        self._audio_cb: AudioCallback | None = None
        self._interrupt_cb: InterruptCallback | None = None

        self._widgets: list[_Widget] = self._build_widgets()

    @staticmethod
    def _build_widgets() -> list[_Widget]:
        return [
            _Widget(
                "menu_file",
                "AXMenuBarItem",
                "File",
                "File",
                (0.14, 0.005, 0.19, 0.035),
                "menu",
                (44, 48, 56),
            ),
            _Widget(
                "menu_edit",
                "AXMenuBarItem",
                "Edit",
                "Edit",
                (0.20, 0.005, 0.25, 0.035),
                "menu",
                (44, 48, 56),
            ),
            _Widget(
                "menu_view",
                "AXMenuBarItem",
                "View",
                "View",
                (0.26, 0.005, 0.31, 0.035),
                "menu",
                (44, 48, 56),
            ),
            _Widget(
                "search",
                "AXTextField",
                "Search Input",
                "Search",
                (0.12, 0.155, 0.58, 0.210),
                "input",
                (255, 255, 255),
                (24, 28, 36),
            ),
            _Widget(
                "btn_search",
                "AXButton",
                "Search",
                "Search",
                (0.60, 0.155, 0.72, 0.210),
                "button",
                (59, 130, 246),
            ),
            _Widget(
                "btn_settings",
                "AXButton",
                "Settings",
                "Settings",
                (0.74, 0.155, 0.88, 0.210),
                "button",
                (90, 98, 112),
            ),
            _Widget(
                "items_list",
                "AXScrollArea",
                "Items",
                "Items",
                (0.12, 0.240, 0.52, 0.670),
                "scroll",
                (248, 250, 252),
                (30, 41, 59),
            ),
            _Widget(
                "message",
                "AXTextArea",
                "Message",
                "Message",
                (0.55, 0.240, 0.88, 0.520),
                "input",
                (255, 255, 255),
                (24, 28, 36),
            ),
            _Widget(
                "btn_cancel",
                "AXButton",
                "Cancel",
                "Cancel",
                (0.12, 0.730, 0.27, 0.800),
                "button",
                (100, 116, 139),
            ),
            _Widget(
                "btn_delete",
                "AXButton",
                "Delete",
                "Delete",
                (0.30, 0.730, 0.45, 0.800),
                "button",
                (220, 38, 38),
            ),
            _Widget(
                "btn_submit",
                "AXButton",
                "Submit",
                "Submit",
                (0.56, 0.730, 0.71, 0.800),
                "button",
                (37, 99, 235),
            ),
            _Widget(
                "btn_send",
                "AXButton",
                "Send",
                "Send",
                (0.73, 0.730, 0.88, 0.800),
                "button",
                (22, 163, 74),
            ),
        ]

    def _px_rect(self, bbox: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        return (
            int(round(bbox[0] * self.width)),
            int(round(bbox[1] * self.height)),
            int(round(bbox[2] * self.width)),
            int(round(bbox[3] * self.height)),
        )

    def _visible_list_rows(self) -> list[tuple[int, str, tuple[float, float, float, float]]]:
        x0, y0, x1, y1 = (0.12, 0.240, 0.52, 0.670)
        start = int(round(self.scroll_offset))
        start = max(0, min(len(self._LIST_ITEMS) - self._LIST_VISIBLE_ROWS, start))
        row_h = (y1 - y0) / self._LIST_VISIBLE_ROWS
        rows: list[tuple[int, str, tuple[float, float, float, float]]] = []
        for slot_idx in range(self._LIST_VISIBLE_ROWS):
            item_idx = start + slot_idx
            ry0 = y0 + slot_idx * row_h
            ry1 = ry0 + row_h
            rows.append((item_idx, self._LIST_ITEMS[item_idx], (x0, ry0, x1, ry1)))
        return rows

    def _dropdown_items(self) -> list[tuple[str, tuple[float, float, float, float]]]:
        if self.active_menu is None or self.active_menu not in self._MENU_ITEMS:
            return []
        anchor_map = {"File": 0.14, "Edit": 0.20, "View": 0.26}
        x0 = anchor_map[self.active_menu]
        x1 = x0 + 0.13
        items: list[tuple[str, tuple[float, float, float, float]]] = []
        for idx, label in enumerate(self._MENU_ITEMS[self.active_menu]):
            y0 = 0.040 + idx * 0.045
            items.append((label, (x0, y0, x1, y0 + 0.042)))
        return items

    def get_widget_center(self, title: str) -> tuple[float, float] | None:
        for w in self._widgets:
            if w.title == title or w.label == title or w.widget_id == title:
                x0, y0, x1, y1 = w.bbox
                return ((x0 + x1) * 0.5, (y0 + y1) * 0.5)
        for label, bbox in self._dropdown_items():
            if label == title:
                x0, y0, x1, y1 = bbox
                return ((x0 + x1) * 0.5, (y0 + y1) * 0.5)
        return None

    def _ensure_ring(self) -> None:
        if self._ring_path is None:
            return
        needed = self.width * self.height * 3
        if self._ring is not None and self._ring.slot_stride >= needed:
            return
        if self._ring is not None:
            self._ring.close(unlink=True)
        self._ring = SharedFrameRing.from_file(
            self._ring_path,
            slot_stride=needed,
            create=True,
            read_only=False,
        )

    def _sync_ring_flags(self) -> None:
        if self._ring is None:
            return
        flags = 0
        if self.human_overridden:
            flags |= FLAG_HUMAN_OVERRIDE
        if self.streaming:
            flags |= FLAG_STREAM_RUNNING
        self._ring.flags = flags

    def _render_image(self) -> Image.Image:
        img = Image.new("RGB", (self.width, self.height), (226, 232, 240))
        draw = ImageDraw.Draw(img)
        font_sm = _load_font(max(12, int(self.height * 0.018)))
        font_md = _load_font(max(14, int(self.height * 0.022)))

        # Menu bar
        bar_h = int(round(0.04 * self.height))
        draw.rectangle((0, 0, self.width, bar_h), fill=(30, 34, 42))
        draw.text((int(0.02 * self.width), int(0.01 * self.height)), self.app_name, fill=(248, 250, 252), font=font_sm)

        # Window frame
        wx0, wy0, wx1, wy1 = self._px_rect((0.08, 0.08, 0.92, 0.90))
        draw.rounded_rectangle((wx0, wy0, wx1, wy1), radius=12, fill=(241, 245, 249), outline=(148, 163, 184), width=2)
        title_h = int(round(0.045 * self.height))
        draw.rectangle((wx0 + 1, wy0 + 1, wx1 - 1, wy0 + title_h), fill=(226, 232, 240))
        draw.text((wx0 + 70, wy0 + 10), self.window_title, fill=(15, 23, 42), font=font_md)
        for idx, col in enumerate(((239, 68, 68), (234, 179, 8), (34, 197, 94))):
            cx = wx0 + 18 + idx * 18
            cy = wy0 + title_h // 2
            draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=col)

        # Widgets
        for w in self._widgets:
            rx0, ry0, rx1, ry1 = self._px_rect(w.bbox)
            if w.kind == "menu":
                fill = (71, 85, 105) if self.active_menu == w.title else w.bg_color
                draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=4, fill=fill)
                draw.text((rx0 + 8, ry0 + 4), w.title, fill=w.fg_color, font=font_sm)
            elif w.kind == "button":
                draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=8, fill=w.bg_color)
                draw.text((rx0 + 16, ry0 + (ry1 - ry0) // 3), w.title, fill=w.fg_color, font=font_md)
            elif w.kind == "input":
                focused = self.focused_id == w.widget_id
                outline = (37, 99, 235) if focused else (148, 163, 184)
                draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=6, fill=w.bg_color, outline=outline, width=2)
                val = self.text_values.get(w.widget_id, "")
                shown = val if val else f"Type {w.label}..."
                if focused and val:
                    shown = f"{val}|"
                text_col = w.fg_color if val else (148, 163, 184)
                draw.text((rx0 + 10, ry0 + 10), shown, fill=text_col, font=font_md)
            elif w.kind == "scroll":
                draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=6, fill=w.bg_color, outline=(148, 163, 184), width=2)

        # Scrollable list rows
        for idx, text, rbbox in self._visible_list_rows():
            rx0, ry0, rx1, ry1 = self._px_rect(rbbox)
            if self.selected_item == idx:
                draw.rectangle((rx0 + 2, ry0 + 2, rx1 - 2, ry1 - 2), fill=(219, 234, 254))
            draw.line((rx0 + 4, ry1, rx1 - 4, ry1), fill=(226, 232, 240), width=1)
            draw.text((rx0 + 12, ry0 + 14), text, fill=(15, 23, 42), font=font_sm)

        # Status banner in right-lower panel
        sx0, sy0, sx1, sy1 = self._px_rect((0.55, 0.545, 0.88, 0.670))
        draw.rounded_rectangle((sx0, sy0, sx1, sy1), radius=6, fill=(255, 255, 255), outline=(203, 213, 225), width=1)
        settings_tag = " [Settings Open]" if self.settings_open else ""
        draw.text(
            (sx0 + 12, sy0 + 14),
            f"Status: {self.status_message}{settings_tag}",
            fill=(30, 41, 59),
            font=font_sm,
        )
        draw.text(
            (sx0 + 12, sy0 + 42),
            f"Scroll: {self.scroll_offset:.1f}  Focus: {self.focused_id or 'none'}",
            fill=(100, 116, 139),
            font=font_sm,
        )

        # Open menu dropdown
        for label, mbbox in self._dropdown_items():
            mx0, my0, mx1, my1 = self._px_rect(mbbox)
            draw.rectangle((mx0, my0, mx1, my1), fill=(255, 255, 255), outline=(148, 163, 184), width=1)
            draw.text((mx0 + 10, my0 + 8), label, fill=(15, 23, 42), font=font_sm)

        # Optional overlay rendering (disabled by default like NSWindow.sharingType = .none)
        if self._render_overlay_in_frame and self.overlay is not None and self.overlay.active:
            if self.overlay.target_bbox is not None:
                tx0, ty0, tx1, ty1 = self._px_rect(self.overlay.target_bbox)
                draw.rectangle((tx0, ty0, tx1, ty1), outline=(239, 68, 68), width=3)
            if self.overlay.click_point is not None:
                cx = int(round(self.overlay.click_point[0] * self.width))
                cy = int(round(self.overlay.click_point[1] * self.height))
                draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), outline=(239, 68, 68), width=2)

        # Subtle cursor marker
        if self._draw_cursor:
            cx = int(round(self.cursor_pos[0] * self.width))
            cy = int(round(self.cursor_pos[1] * self.height))
            poly = [(cx, cy), (cx + 12, cy + 8), (cx + 5, cy + 9), (cx + 3, cy + 16)]
            draw.polygon(poly, fill=(15, 23, 42), outline=(255, 255, 255))

        return img

    async def _emit_frame(self) -> CapturedFrame:
        img = self._render_image()
        rgb = np.asarray(img, dtype=np.uint8)
        dirty, total = _tile_diff_counts(self._prev_rgb, rgb)
        self._prev_rgb = rgb.copy()
        ts = time.monotonic_ns()
        fhash = _hash_rgb(img)

        self._ensure_ring()
        if self._ring is not None:
            self._sync_ring_flags()
            self._ring.write_slot(
                rgb,
                pixel_format=PIXEL_FORMAT_RGB888,
                timestamp_ns=ts,
                logical_size=(self.width, self.height),
                frame_hash=fhash,
                dirty_tile_count=dirty,
                total_tile_count=total,
            )

        frame = CapturedFrame(
            image=img,
            frame_hash=fhash,
            timestamp_ns=ts,
            logical_size=(self.width, self.height),
            pixel_size=(self.width, self.height),
            dirty_tile_count=dirty,
            total_tile_count=total,
            display_origin=(0, 0),
        )
        self._latest_frame = frame
        async with self._frame_cond:
            self._frame_cond.notify_all()
        await invoke_callback(self._frame_cb, frame)
        return frame

    async def connect(self) -> None:
        self.connected = True
        self._ensure_ring()

    async def close(self) -> None:
        self.streaming = False
        self.audio_running = False
        self.connected = False
        if self._ring is not None:
            self._ring.close(unlink=True)
            self._ring = None

    async def doctor(self) -> dict[str, Any]:
        return {
            "platform": "simulated",
            "bridge": "simulated",
            "ok": True,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "human_overridden": self.human_overridden,
        }

    async def start_stream(
        self,
        fps: int = 15,
        width: int = 1280,
        height: int = 800,
    ) -> None:
        self.fps = int(fps)
        self.width = int(width)
        self.height = int(height)
        self.streaming = True
        await self._emit_frame()

    async def stop_stream(self) -> None:
        self.streaming = False
        self._sync_ring_flags()

    async def latest_frame(self) -> CapturedFrame | None:
        if self._latest_frame is None and self.connected:
            return await self._emit_frame()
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

    def _require_not_overridden(self) -> None:
        if self.human_overridden:
            raise BridgeError("Human override is active; call clear_human_override() first")

    async def click(
        self,
        x: float,
        y: float,
        button: str = "left",
        count: int = 1,
        speed: str = "fast",
    ) -> None:
        self._require_not_overridden()
        nx, ny = clamp_unit(x), clamp_unit(y)
        self.cursor_pos = (nx, ny)
        self._select_all_pending = False

        hit_title: str | None = None
        for label, bbox in self._dropdown_items():
            if _contains(bbox, nx, ny):
                hit_title = label
                self.status_message = f"Menu: {self.active_menu} -> {label}"
                self.active_menu = None
                break

        if hit_title is None:
            for idx, text, rbbox in self._visible_list_rows():
                if _contains(rbbox, nx, ny):
                    self.selected_item = idx
                    hit_title = text
                    self.status_message = f"Selected {text}"
                    break

        if hit_title is None:
            for w in self._widgets:
                if not _contains(w.bbox, nx, ny):
                    continue
                hit_title = w.title
                if w.kind == "input":
                    self.focused_id = w.widget_id
                    self.status_message = f"Focused {w.label}"
                elif w.kind == "menu":
                    self.active_menu = None if self.active_menu == w.title else w.title
                elif w.widget_id == "btn_submit":
                    self.submitted_values.append(dict(self.text_values))
                    self.status_message = "Submitted"
                elif w.widget_id == "btn_send":
                    self.sent_messages.append(self.text_values["message"])
                    self.status_message = "Sent"
                elif w.widget_id == "btn_cancel":
                    self.active_menu = None
                    self.settings_open = False
                    self.status_message = "Cancelled"
                elif w.widget_id == "btn_delete":
                    target = self.focused_id or "search"
                    self.text_values[target] = ""
                    self.selected_item = None
                    self.status_message = "Deleted"
                elif w.widget_id == "btn_settings":
                    self.settings_open = not self.settings_open
                    self.status_message = "Settings"
                elif w.widget_id == "btn_search":
                    self.status_message = f"Search: {self.text_values['search']}"
                break

        self.click_history.append(
            {
                "x": nx,
                "y": ny,
                "button": button,
                "count": int(count),
                "speed": speed,
                "target": hit_title,
                "timestamp_ns": time.monotonic_ns(),
            }
        )
        await self._emit_frame()

    async def move(self, x: float, y: float, speed: str = "fast") -> None:
        self._require_not_overridden()
        self.cursor_pos = (clamp_unit(x), clamp_unit(y))
        await self._emit_frame()

    async def drag(
        self,
        from_x: float,
        from_y: float,
        to_x: float,
        to_y: float,
        speed: str = "fast",
    ) -> None:
        self._require_not_overridden()
        fx, fy = clamp_unit(from_x), clamp_unit(from_y)
        tx, ty = clamp_unit(to_x), clamp_unit(to_y)
        self.cursor_pos = (tx, ty)
        self.drag_history.append(
            {
                "from_x": fx,
                "from_y": fy,
                "to_x": tx,
                "to_y": ty,
                "speed": speed,
                "timestamp_ns": time.monotonic_ns(),
            }
        )
        await self._emit_frame()

    async def scroll(self, x: float, y: float, dx: float, dy: float) -> None:
        self._require_not_overridden()
        nx, ny = clamp_unit(x), clamp_unit(y)
        self.cursor_pos = (nx, ny)
        max_scroll = float(max(0, len(self._LIST_ITEMS) - self._LIST_VISIBLE_ROWS))
        self.scroll_offset = max(0.0, min(max_scroll, self.scroll_offset - float(dy)))
        self.scroll_history.append(
            {"x": nx, "y": ny, "dx": float(dx), "dy": float(dy), "offset": self.scroll_offset}
        )
        await self._emit_frame()

    async def type_text(self, text: str, interval_ms: float = 0.0) -> None:
        self._require_not_overridden()
        target = self.focused_id or "search"
        self.focused_id = target
        if self._select_all_pending:
            self.text_values[target] = text
            self._select_all_pending = False
        else:
            self.text_values[target] = self.text_values.get(target, "") + text
        await self._emit_frame()

    async def key_combo(self, keys: Sequence[str]) -> None:
        self._require_not_overridden()
        combo = [str(k).lower() for k in keys]
        self.key_history.append(combo)
        target = self.focused_id or "search"
        if combo in (["backspace"], ["delete"]):
            self.text_values[target] = self.text_values.get(target, "")[:-1]
        elif combo in (["cmd", "a"], ["command", "a"]):
            self._select_all_pending = True
        elif combo in (["escape"], ["esc"]):
            self.active_menu = None
            self.settings_open = False
        elif combo in (["return"], ["enter"]):
            if target == "message":
                self.sent_messages.append(self.text_values["message"])
                self.status_message = "Sent"
            else:
                self.submitted_values.append(dict(self.text_values))
                self.status_message = "Submitted"
        await self._emit_frame()

    async def open_app(self, name: str) -> None:
        self.opened_apps.append(name)
        self.app_name = name
        self.window_title = f"{name} — Workspace"
        self.status_message = f"Opened {name}"
        await self._emit_frame()

    def _widget_to_ax(self, w: _Widget) -> AXElement:
        val: str | None = None
        focused = False
        if w.kind == "input":
            val = self.text_values.get(w.widget_id, "")
            focused = self.focused_id == w.widget_id
        return AXElement(
            role=w.role,
            title=w.title,
            label=w.label,
            value=val,
            enabled=True,
            focused=focused,
            bbox=w.bbox,
            app_name=self.app_name,
            pid=self.pid,
        )

    async def ax_hit_test(self, x: float, y: float) -> AXElement | None:
        nx, ny = clamp_unit(x), clamp_unit(y)
        for label, bbox in self._dropdown_items():
            if _contains(bbox, nx, ny):
                return AXElement(
                    role="AXMenuItem",
                    title=label,
                    label=label,
                    bbox=bbox,
                    app_name=self.app_name,
                    pid=self.pid,
                )
        for idx, text, rbbox in self._visible_list_rows():
            if _contains(rbbox, nx, ny):
                return AXElement(
                    role="AXStaticText",
                    title=text,
                    label=text,
                    value="selected" if self.selected_item == idx else None,
                    bbox=rbbox,
                    app_name=self.app_name,
                    pid=self.pid,
                )
        for w in self._widgets:
            if _contains(w.bbox, nx, ny):
                return self._widget_to_ax(w)
        if _contains((0.08, 0.08, 0.92, 0.90), nx, ny):
            return AXElement(
                role="AXWindow",
                title=self.window_title,
                label=self.window_title,
                bbox=(0.08, 0.08, 0.92, 0.90),
                app_name=self.app_name,
                pid=self.pid,
            )
        return None

    async def ax_snapshot(
        self,
        max_depth: int = 5,
        max_nodes: int = 120,
        timeout_ms: int = 15,
    ) -> AXSnapshot:
        elements: list[AXElement] = [
            AXElement(
                role="AXWindow",
                title=self.window_title,
                label=self.window_title,
                bbox=(0.08, 0.08, 0.92, 0.90),
                app_name=self.app_name,
                pid=self.pid,
            )
        ]
        if max_depth >= 1:
            for w in self._widgets:
                elements.append(self._widget_to_ax(w))
        if max_depth >= 2:
            for idx, text, rbbox in self._visible_list_rows():
                elements.append(
                    AXElement(
                        role="AXStaticText",
                        title=text,
                        label=text,
                        value="selected" if self.selected_item == idx else None,
                        bbox=rbbox,
                        app_name=self.app_name,
                        pid=self.pid,
                    )
                )
            for label, bbox in self._dropdown_items():
                elements.append(
                    AXElement(
                        role="AXMenuItem",
                        title=label,
                        label=label,
                        bbox=bbox,
                        app_name=self.app_name,
                        pid=self.pid,
                    )
                )
        return AXSnapshot(
            app_name=self.app_name,
            pid=self.pid,
            window_title=self.window_title,
            elements=elements[:max_nodes],
        )

    async def set_overlay(self, spec: OverlaySpec) -> None:
        self.overlay = spec
        if self._render_overlay_in_frame and self.connected:
            await self._emit_frame()

    async def start_audio(self, sample_rate: int = 16000, chunk_ms: int = 20) -> None:
        self.sample_rate = int(sample_rate)
        self.chunk_ms = int(chunk_ms)
        self.audio_running = True

    async def stop_audio(self) -> None:
        self.audio_running = False

    async def clear_human_override(self) -> None:
        self.human_overridden = False
        self._sync_ring_flags()

    async def is_human_overridden(self) -> bool:
        return self.human_overridden

    async def inject_human_interrupt(
        self,
        reason: str = "mouse_move",
        x: float = 0.5,
        y: float = 0.5,
    ) -> HumanInterruptEvent:
        """Simulate physical user input preempting the agent."""
        self.human_overridden = True
        self._sync_ring_flags()
        evt = HumanInterruptEvent(
            reason=reason,
            x=clamp_unit(x),
            y=clamp_unit(y),
            timestamp_ns=time.monotonic_ns(),
        )
        self.last_interrupt = evt
        await invoke_callback(self._interrupt_cb, evt)
        return evt

    async def inject_audio_pcm(
        self,
        samples: np.ndarray | Sequence[float],
        *,
        sample_rate: int | None = None,
        timestamp_ns: int | None = None,
    ) -> None:
        """Inject a float32 PCM chunk into the registered audio callback."""
        arr = np.ascontiguousarray(np.asarray(samples, dtype=np.float32)).reshape(-1)
        ts = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
        sr = self.sample_rate if sample_rate is None else int(sample_rate)
        await invoke_callback(self._audio_cb, ts, sr, arr)

    def set_frame_callback(self, cb: FrameCallback | None) -> None:
        self._frame_cb = cb

    def set_audio_callback(self, cb: AudioCallback | None) -> None:
        self._audio_cb = cb

    def set_interrupt_callback(self, cb: InterruptCallback | None) -> None:
        self._interrupt_cb = cb
