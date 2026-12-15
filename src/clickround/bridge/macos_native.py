"""Native macOS bridge communicating with ``clickround-mac`` over UDS and POSIX SHM."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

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
)
from clickround.config import DaemonConfig
from clickround.protocol import (
    FLAG_HUMAN_OVERRIDE,
    MSG_AUDIO_PCM_FRAME,
    MSG_JSON_COMMAND,
    MSG_JSON_EVENT,
    MSG_JSON_RESPONSE,
    SharedFrameRing,
    decode_audio_pcm,
    decode_json_payload,
    encode_json_command,
    read_wire_frame,
)


def find_native_binary(explicit: str | Path | None = None) -> Path | None:
    """Locate a compiled ``clickround-mac`` executable if present."""
    candidates: list[Path] = []
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_file() and os.access(p, os.X_OK) else None

    env_bin = os.environ.get("CLICKROUND_MAC_BIN")
    if env_bin:
        candidates.append(Path(env_bin))

    repo_root = Path(__file__).resolve().parents[3]
    for root in (repo_root, Path.cwd()):
        build_dir = root / "native" / "clickround-mac" / ".build"
        candidates.extend(
            [
                build_dir / "release" / "clickround-mac",
                build_dir / "debug" / "clickround-mac",
                build_dir / "arm64-apple-macosx" / "release" / "clickround-mac",
                build_dir / "arm64-apple-macosx" / "debug" / "clickround-mac",
                build_dir / "x86_64-apple-macosx" / "release" / "clickround-mac",
                build_dir / "x86_64-apple-macosx" / "debug" / "clickround-mac",
            ]
        )

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    which_bin = shutil.which("clickround-mac")
    return Path(which_bin) if which_bin else None


def _parse_bbox(raw: Any) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    return None


def _parse_ax_element(raw: dict[str, Any]) -> AXElement:
    return AXElement(
        role=str(raw.get("role", "")),
        title=str(raw.get("title", "")),
        label=str(raw.get("label", "")),
        value=raw.get("value"),
        enabled=bool(raw.get("enabled", True)),
        focused=bool(raw.get("focused", False)),
        bbox=_parse_bbox(raw.get("bbox")),
        app_name=str(raw.get("app_name", "")),
        pid=int(raw.get("pid", 0)),
    )


class MacOSNativeBridge(DesktopBridge):
    """High-speed desktop bridge backed by the Swift ``clickround-mac`` daemon."""

    def __init__(
        self,
        config: DaemonConfig | None = None,
        *,
        binary_path: str | Path | None = None,
        auto_spawn: bool = True,
        connect_timeout_s: float = 5.0,
        rpc_timeout_s: float = 5.0,
    ) -> None:
        self.config = config or DaemonConfig()
        self._explicit_binary = binary_path
        self._auto_spawn = auto_spawn
        self._connect_timeout_s = connect_timeout_s
        self._rpc_timeout_s = rpc_timeout_s

        self._proc: asyncio.subprocess.Process | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._pending: dict[str, asyncio.Future[dict[str, Any] | None]] = {}

        self._ring: SharedFrameRing | None = None
        self._latest_frame: CapturedFrame | None = None
        self._latest_logical_size: tuple[int, int] | None = None
        self._latest_display_origin: tuple[int, int] = (0, 0)
        self._frame_cond = asyncio.Condition()

        self._human_overridden = False
        self._active_app_info: dict[str, Any] = {}
        self._frame_cb: FrameCallback | None = None
        self._audio_cb: AudioCallback | None = None
        self._interrupt_cb: InterruptCallback | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    async def connect(self) -> None:
        if self._writer is not None and not self._writer.is_closing():
            return

        sock = self.config.socket_path
        try:
            self._reader, self._writer = await asyncio.open_unix_connection(sock)
        except (FileNotFoundError, ConnectionRefusedError):
            if not self._auto_spawn:
                raise BridgeError(f"Daemon socket not reachable at {sock}")
            await self._spawn_and_connect()

        self._reader_task = asyncio.create_task(self._read_loop())
        try:
            await self._rpc("ping")
        except Exception:
            await self.close()
            raise

        with contextlib.suppress(FileNotFoundError):
            self._ensure_ring()

    async def _spawn_and_connect(self) -> None:
        binary = find_native_binary(self._explicit_binary)
        if binary is None:
            if sys.platform != "darwin":
                raise BridgeError(
                    "clickround-mac binary not found (native bridge requires macOS or simulated=True)"
                )
            raise BridgeError("clickround-mac binary not found; build native/clickround-mac first")

        sock_path = Path(self.config.socket_path)
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        if sock_path.exists():
            with contextlib.suppress(OSError):
                sock_path.unlink()

        args = [
            str(binary),
            "--socket",
            self.config.socket_path,
            "--shm",
            self.config.shm_name,
            "--fps",
            str(self.config.fps),
            "--width",
            str(self.config.capture_width),
            "--height",
            str(self.config.capture_height),
        ]
        self._proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._connect_timeout_s
        last_err: Exception | None = None
        while loop.time() < deadline:
            if self._proc.returncode is not None:
                stderr_bytes = (
                    await self._proc.stderr.read() if self._proc.stderr is not None else b""
                )
                msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise BridgeError(
                    f"clickround-mac exited early with code {self._proc.returncode}: {msg}"
                )
            try:
                self._reader, self._writer = await asyncio.open_unix_connection(
                    self.config.socket_path
                )
                return
            except (FileNotFoundError, ConnectionRefusedError, OSError) as exc:
                last_err = exc
                await asyncio.sleep(0.03)

        raise BridgeError(
            f"Timed out waiting for clickround-mac at {self.config.socket_path}: {last_err}"
        )

    async def close(self) -> None:
        if self._writer is not None and not self._writer.is_closing() and self._proc is not None:
            with contextlib.suppress(Exception):
                await self._rpc("shutdown", timeout_s=1.0)

        if self._reader_task is not None:
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader_task
            self._reader_task = None

        current_task = asyncio.current_task()
        for task in list(self._bg_tasks):
            if task is not current_task and not task.done():
                task.cancel()
        for task in list(self._bg_tasks):
            if task is not current_task:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._bg_tasks.clear()

        if self._writer is not None:
            self._writer.close()
            with contextlib.suppress(Exception):
                await self._writer.wait_closed()
            self._writer = None
        self._reader = None

        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(BridgeError("Bridge closed"))
        self._pending.clear()

        if self._ring is not None:
            self._ring.close(unlink=False)
            self._ring = None

        if self._proc is not None:
            if self._proc.returncode is None:
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=1.5)
                except asyncio.TimeoutError:
                    self._proc.terminate()
                    try:
                        await asyncio.wait_for(self._proc.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        self._proc.kill()
                        await self._proc.wait()
            self._proc = None

    def _ensure_ring(self) -> SharedFrameRing | None:
        if self._ring is not None:
            return self._ring
        self._ring = SharedFrameRing.attach_posix(self.config.shm_name, read_only=True)
        return self._ring

    def _read_ring_frame(self) -> CapturedFrame | None:
        try:
            ring = self._ensure_ring()
        except FileNotFoundError:
            return None
        if ring is None:
            return None
        decoded = ring.read_latest(copy=True, decode_image=True)
        if decoded is None or decoded.image is None:
            return None
        hdr = decoded.header
        self._latest_logical_size = (hdr.logical_width, hdr.logical_height)
        self._latest_display_origin = (hdr.display_origin_x, hdr.display_origin_y)
        frame = CapturedFrame(
            image=decoded.image,
            frame_hash=hdr.frame_hash,
            timestamp_ns=hdr.timestamp_ns,
            logical_size=(hdr.logical_width, hdr.logical_height),
            pixel_size=(hdr.width, hdr.height),
            dirty_tile_count=hdr.dirty_tile_count,
            total_tile_count=hdr.total_tile_count,
            display_origin=(hdr.display_origin_x, hdr.display_origin_y),
        )
        self._latest_frame = frame
        return frame

    def _dispatch_callback(self, cb: Callable[..., Any] | None, *args: Any) -> None:
        if cb is None:
            return
        res = cb(*args)
        if inspect.isawaitable(res):
            coro = res if inspect.iscoroutine(res) else asyncio.sleep(0)
            if not inspect.iscoroutine(res):

                async def _await_any() -> Any:
                    return await res

                coro = _await_any()
            task = asyncio.create_task(coro)
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

    async def _read_loop(self) -> None:
        assert self._reader is not None
        try:
            while True:
                msg_type, payload = await read_wire_frame(self._reader)
                if msg_type == MSG_JSON_RESPONSE:
                    msg = decode_json_payload(payload)
                    cmd_id = str(msg.get("id", ""))
                    fut = self._pending.pop(cmd_id, None)
                    if fut is not None and not fut.done():
                        if msg.get("ok", False):
                            fut.set_result(msg.get("result"))
                        else:
                            fut.set_exception(
                                BridgeError(str(msg.get("error") or "Daemon command failed"))
                            )
                elif msg_type == MSG_JSON_EVENT:
                    msg = decode_json_payload(payload)
                    await self._handle_event(
                        str(msg.get("event", "")),
                        msg.get("data") or {},
                    )
                elif msg_type == MSG_AUDIO_PCM_FRAME:
                    ts_ns, sample_rate, samples = decode_audio_pcm(payload)
                    self._dispatch_callback(self._audio_cb, ts_ns, sample_rate, samples)
                elif msg_type == MSG_JSON_COMMAND:
                    continue
        except (asyncio.IncompleteReadError, EOFError, ConnectionResetError):
            pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(BridgeError(f"UDS reader failed: {exc}"))
            self._pending.clear()
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(BridgeError("Daemon connection closed"))
            self._pending.clear()

    async def _handle_event(self, event: str, data: dict[str, Any]) -> None:
        if event == "frame_ready":
            frame = self._read_ring_frame()
            if frame is not None:
                async with self._frame_cond:
                    self._frame_cond.notify_all()
                self._dispatch_callback(self._frame_cb, frame)
        elif event == "human_interrupt":
            self._human_overridden = True
            evt = HumanInterruptEvent(
                reason=str(data.get("reason", "unknown")),
                x=float(data.get("x", 0.0)),
                y=float(data.get("y", 0.0)),
                timestamp_ns=int(data.get("timestamp_ns", 0)),
            )
            self._dispatch_callback(self._interrupt_cb, evt)
        elif event == "app_focus_changed":
            self._active_app_info = dict(data)
        elif event == "safety_cancel":
            if data.get("human_override"):
                self._human_overridden = True

    async def _rpc(
        self,
        op: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any] | None:
        if self._writer is None or self._writer.is_closing():
            raise BridgeError("Bridge is not connected")
        cmd_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any] | None] = loop.create_future()
        self._pending[cmd_id] = fut
        frame = encode_json_command(cmd_id, op, params)
        try:
            async with self._write_lock:
                self._writer.write(frame)
                await self._writer.drain()
            return await asyncio.wait_for(fut, timeout=timeout_s or self._rpc_timeout_s)
        except Exception:
            self._pending.pop(cmd_id, None)
            raise

    def _to_point_params(self, x: float, y: float) -> dict[str, Any]:
        nx = clamp_unit(x)
        ny = clamp_unit(y)
        if self._latest_logical_size is not None:
            lw, lh = self._latest_logical_size
            ox, oy = self._latest_display_origin
            if lw > 0 and lh > 0:
                return {
                    "x": ox + nx * float(lw),
                    "y": oy + ny * float(lh),
                    "normalized": False,
                }
        return {"x": nx, "y": ny, "normalized": True}

    def _to_drag_params(
        self,
        from_x: float,
        from_y: float,
        to_x: float,
        to_y: float,
        speed: str,
    ) -> dict[str, Any]:
        fx, fy = clamp_unit(from_x), clamp_unit(from_y)
        tx, ty = clamp_unit(to_x), clamp_unit(to_y)
        if self._latest_logical_size is not None:
            lw, lh = self._latest_logical_size
            ox, oy = self._latest_display_origin
            if lw > 0 and lh > 0:
                return {
                    "from_x": ox + fx * float(lw),
                    "from_y": oy + fy * float(lh),
                    "to_x": ox + tx * float(lw),
                    "to_y": oy + ty * float(lh),
                    "speed": speed,
                    "normalized": False,
                }
        return {
            "from_x": fx,
            "from_y": fy,
            "to_x": tx,
            "to_y": ty,
            "speed": speed,
            "normalized": True,
        }

    async def doctor(self) -> dict[str, Any]:
        if self._writer is not None and not self._writer.is_closing():
            return (await self._rpc("doctor")) or {}
        binary = find_native_binary(self._explicit_binary)
        if binary is None:
            return {
                "platform": sys.platform,
                "binary_found": False,
                "ok": False,
            }
        proc = await asyncio.create_subprocess_exec(
            str(binary),
            "--doctor",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout_b, _ = await proc.communicate()
        try:
            return json.loads(stdout_b.decode("utf-8"))
        except Exception:
            return {"platform": sys.platform, "binary": str(binary), "returncode": proc.returncode}

    async def start_stream(
        self,
        fps: int = 15,
        width: int = 1280,
        height: int = 800,
    ) -> None:
        await self._rpc("start_stream", {"fps": int(fps), "width": int(width), "height": int(height)})
        with contextlib.suppress(FileNotFoundError):
            self._ensure_ring()

    async def stop_stream(self) -> None:
        await self._rpc("stop_stream")

    async def latest_frame(self) -> CapturedFrame | None:
        frame = self._read_ring_frame()
        return frame if frame is not None else self._latest_frame

    async def wait_for_frame(self, timeout_s: float = 1.0) -> CapturedFrame | None:
        frame = await self.latest_frame()
        if frame is not None:
            return frame

        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, float(timeout_s))
        async with self._frame_cond:
            while True:
                frame = await self.latest_frame()
                if frame is not None:
                    return frame
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return None
                try:
                    await asyncio.wait_for(self._frame_cond.wait(), timeout=min(remaining, 0.05))
                except asyncio.TimeoutError:
                    frame = await self.latest_frame()
                    if frame is not None:
                        return frame
                    if loop.time() >= deadline:
                        return None

    async def click(
        self,
        x: float,
        y: float,
        button: str = "left",
        count: int = 1,
        speed: str = "fast",
    ) -> None:
        params = self._to_point_params(x, y)
        params.update({"button": button, "count": int(count), "speed": speed})
        await self._rpc("click", params)

    async def move(self, x: float, y: float, speed: str = "fast") -> None:
        params = self._to_point_params(x, y)
        params["speed"] = speed
        await self._rpc("move", params)

    async def drag(
        self,
        from_x: float,
        from_y: float,
        to_x: float,
        to_y: float,
        speed: str = "fast",
    ) -> None:
        await self._rpc("drag", self._to_drag_params(from_x, from_y, to_x, to_y, speed))

    async def scroll(self, x: float, y: float, dx: float, dy: float) -> None:
        params = self._to_point_params(x, y)
        params.update({"dx": float(dx), "dy": float(dy)})
        await self._rpc("scroll", params)

    async def type_text(self, text: str, interval_ms: float = 0.0) -> None:
        await self._rpc("type_text", {"text": text, "interval_ms": float(interval_ms)})

    async def key_combo(self, keys: Sequence[str]) -> None:
        await self._rpc("key_combo", {"keys": [str(k) for k in keys]})

    async def open_app(self, name: str) -> None:
        await self._rpc("open_app", {"name": name})

    async def ax_hit_test(self, x: float, y: float) -> AXElement | None:
        res = await self._rpc("ax_hit_test", self._to_point_params(x, y))
        if not res:
            return None
        raw = res.get("element") if "element" in res else res
        if not isinstance(raw, dict):
            return None
        if not raw.get("role") and not raw.get("title") and raw.get("bbox") is None:
            return None
        return _parse_ax_element(raw)

    async def ax_snapshot(
        self,
        max_depth: int = 5,
        max_nodes: int = 120,
        timeout_ms: int = 15,
    ) -> AXSnapshot:
        res = (
            await self._rpc(
                "ax_snapshot",
                {
                    "max_depth": int(max_depth),
                    "max_nodes": int(max_nodes),
                    "timeout_ms": int(timeout_ms),
                },
            )
            or {}
        )
        elements = [
            _parse_ax_element(item)
            for item in res.get("elements", [])
            if isinstance(item, dict)
        ]
        return AXSnapshot(
            app_name=str(res.get("app_name", "")),
            pid=int(res.get("pid", 0)),
            window_title=str(res.get("window_title", "")),
            elements=elements,
        )

    async def set_overlay(self, spec: OverlaySpec) -> None:
        await self._rpc("set_overlay", spec.to_dict())

    async def start_audio(self, sample_rate: int = 16000, chunk_ms: int = 20) -> None:
        await self._rpc(
            "start_audio",
            {"sample_rate": int(sample_rate), "chunk_ms": int(chunk_ms)},
        )

    async def stop_audio(self) -> None:
        await self._rpc("stop_audio")

    async def clear_human_override(self) -> None:
        await self._rpc("clear_human_override")
        self._human_overridden = False

    async def is_human_overridden(self) -> bool:
        if self._ring is not None:
            return bool(self._ring.flags & FLAG_HUMAN_OVERRIDE)
        return self._human_overridden

    def set_frame_callback(self, cb: FrameCallback | None) -> None:
        self._frame_cb = cb

    def set_audio_callback(self, cb: AudioCallback | None) -> None:
        self._audio_cb = cb

    def set_interrupt_callback(self, cb: InterruptCallback | None) -> None:
        self._interrupt_cb = cb
