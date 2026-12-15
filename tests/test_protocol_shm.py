"""Tests for POSIX SHM frame ring, UDS wire framing, and desktop bridges."""

from __future__ import annotations

import asyncio
import os
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from clickround.bridge import (
    AXElement,
    BridgeError,
    CapturedFrame,
    HumanInterruptEvent,
    MacOSFallbackBridge,
    MacOSNativeBridge,
    OverlaySpec,
    SimulatedDesktopBridge,
    create_desktop_bridge,
)
from clickround.config import DaemonConfig
from clickround.protocol import (
    AUDIO_HEADER_STRUCT,
    CLICKROUND_EVENT_MAGIC,
    FLAG_HUMAN_OVERRIDE,
    FLAG_STREAM_RUNNING,
    MSG_AUDIO_PCM_FRAME,
    MSG_JSON_COMMAND,
    MSG_JSON_EVENT,
    MSG_JSON_RESPONSE,
    PIXEL_FORMAT_BGRA8888,
    PIXEL_FORMAT_RGB888,
    RING_HEADER_SIZE,
    RING_HEADER_STRUCT,
    RING_MAGIC,
    RING_SLOT_COUNT,
    RING_TOTAL_HEADER_BYTES,
    RING_VERSION,
    SLOT_HEADER_SIZE,
    SLOT_HEADER_STRUCT,
    WIRE_HEADER_STRUCT,
    RingHeader,
    SharedFrameRing,
    SlotHeader,
    WireStreamDecoder,
    decode_audio_pcm,
    decode_json_payload,
    encode_audio_pcm,
    encode_json_command,
    encode_json_event,
    encode_json_response,
    read_wire_frame,
    write_wire_frame,
)


def test_binary_abi_struct_sizes_and_offsets() -> None:
    assert RING_HEADER_STRUCT.size == RING_HEADER_SIZE == 64
    assert SLOT_HEADER_STRUCT.size == SLOT_HEADER_SIZE == 64
    assert RING_TOTAL_HEADER_BYTES == 64 + RING_SLOT_COUNT * 64 == 256
    assert WIRE_HEADER_STRUCT.size == 5
    assert AUDIO_HEADER_STRUCT.size == 16
    assert CLICKROUND_EVENT_MAGIC == 0x434C_4B52_5359_4E54

    ring_hdr = RingHeader(
        magic=RING_MAGIC,
        version=RING_VERSION,
        slot_count=3,
        slot_stride=4096,
        write_seq=42,
        latest_slot=2,
        flags=FLAG_HUMAN_OVERRIDE | FLAG_STREAM_RUNNING,
    )
    packed_ring = ring_hdr.pack()
    assert len(packed_ring) == 64
    assert struct.unpack_from("<I", packed_ring, 0)[0] == RING_MAGIC
    assert struct.unpack_from("<I", packed_ring, 4)[0] == RING_VERSION
    assert struct.unpack_from("<I", packed_ring, 8)[0] == 3
    assert struct.unpack_from("<I", packed_ring, 12)[0] == 4096
    assert struct.unpack_from("<Q", packed_ring, 16)[0] == 42
    assert struct.unpack_from("<I", packed_ring, 24)[0] == 2
    assert struct.unpack_from("<I", packed_ring, 28)[0] == 3
    assert RingHeader.unpack(packed_ring) == ring_hdr

    slot_hdr = SlotHeader(
        seq=99,
        timestamp_ns=123456789,
        width=2560,
        height=1600,
        logical_width=1280,
        logical_height=800,
        display_origin_x=-1440,
        display_origin_y=-900,
        frame_hash=0x1234_5678_9ABC_DEF0,
        dirty_tile_count=7,
        total_tile_count=2000,
        pixel_format=PIXEL_FORMAT_BGRA8888,
        reserved=0,
    )
    packed_slot = slot_hdr.pack()
    assert len(packed_slot) == 64
    assert struct.unpack_from("<Q", packed_slot, 0)[0] == 99
    assert struct.unpack_from("<Q", packed_slot, 8)[0] == 123456789
    assert struct.unpack_from("<I", packed_slot, 16)[0] == 2560
    assert struct.unpack_from("<I", packed_slot, 20)[0] == 1600
    assert struct.unpack_from("<I", packed_slot, 24)[0] == 1280
    assert struct.unpack_from("<I", packed_slot, 28)[0] == 800
    assert struct.unpack_from("<i", packed_slot, 32)[0] == -1440
    assert struct.unpack_from("<i", packed_slot, 36)[0] == -900
    assert struct.unpack_from("<Q", packed_slot, 40)[0] == 0x1234_5678_9ABC_DEF0
    assert struct.unpack_from("<I", packed_slot, 48)[0] == 7
    assert struct.unpack_from("<I", packed_slot, 52)[0] == 2000
    assert struct.unpack_from("<I", packed_slot, 56)[0] == PIXEL_FORMAT_BGRA8888
    assert struct.unpack_from("<I", packed_slot, 60)[0] == 0
    assert SlotHeader.unpack(packed_slot) == slot_hdr


def test_file_backed_ring_triple_buffer_wraparound_and_flags(tmp_path: Path) -> None:
    ring_file = tmp_path / "frames.ring"
    w, h = 64, 48
    stride = w * h * 3

    writer = SharedFrameRing.from_file(ring_file, slot_stride=stride, create=True)
    reader = SharedFrameRing.attach(file_path=ring_file, read_only=True)
    try:
        assert reader.read_latest() is None
        writer.flags = FLAG_STREAM_RUNNING
        assert reader.flags == FLAG_STREAM_RUNNING

        with pytest.raises(PermissionError):
            reader.flags = 0

        for idx in range(1, 11):
            color = np.array([(idx * 17) % 256, (idx * 31) % 256, (idx * 47) % 256], dtype=np.uint8)
            frame_arr = np.broadcast_to(color, (h, w, 3)).copy()
            writer.write_slot(
                frame_arr,
                pixel_format=PIXEL_FORMAT_RGB888,
                timestamp_ns=1000 * idx,
                logical_size=(32, 24),
                display_origin=(-32, 0),
                frame_hash=0xAA00 + idx,
                dirty_tile_count=idx,
                total_tile_count=12,
            )

        decoded = reader.read_latest()
        assert decoded is not None
        assert decoded.header.seq == 10
        assert decoded.header.frame_hash == 0xAA00 + 10
        assert decoded.header.dirty_tile_count == 10
        assert decoded.header.total_tile_count == 12
        assert (decoded.header.logical_width, decoded.header.logical_height) == (32, 24)
        assert (decoded.header.display_origin_x, decoded.header.display_origin_y) == (-32, 0)
        expected_color = np.array(
            [(10 * 17) % 256, (10 * 31) % 256, (10 * 47) % 256],
            dtype=np.uint8,
        )
        assert np.all(decoded.pixels == expected_color)
        assert decoded.image is not None
        assert decoded.image.size == (w, h)
        assert decoded.image.mode == "RGB"

        writer.flags = FLAG_STREAM_RUNNING | FLAG_HUMAN_OVERRIDE
        assert reader.flags & FLAG_HUMAN_OVERRIDE

        # Zero-copy NumPy view mode
        zc = reader.read_latest(copy=False, decode_image=False)
        assert zc is not None
        assert zc.image is None
        assert np.all(zc.pixels == expected_color)
        del zc
    finally:
        reader.close(unlink=False)
        assert ring_file.exists()
        writer.close(unlink=True)
        assert not ring_file.exists()


def test_posix_shm_bgra_and_reader_never_unlinks() -> None:
    shm_name = f"/cr_t_{os.getpid()}_{time.monotonic_ns() & 0xFFFF:x}"
    w, h = 16, 12
    writer = SharedFrameRing.create_posix(shm_name, slot_stride=w * h * 4)
    reader = SharedFrameRing.attach_posix(shm_name, read_only=True)
    try:
        bgra = np.zeros((h, w, 4), dtype=np.uint8)
        bgra[:, :, 0] = 15   # B
        bgra[:, :, 1] = 45   # G
        bgra[:, :, 2] = 200  # R
        bgra[:, :, 3] = 255  # A
        writer.write_slot(bgra, pixel_format=PIXEL_FORMAT_BGRA8888, frame_hash=777)

        reader.close(unlink=False)
        reader2 = SharedFrameRing.attach_posix(shm_name, read_only=True)
        try:
            decoded = reader2.read_latest()
            assert decoded is not None
            assert decoded.pixels.shape == (h, w, 4)
            assert decoded.image is not None
            assert decoded.image.mode == "RGB"
            rgb = np.asarray(decoded.image)
            assert tuple(int(c) for c in rgb[0, 0]) == (200, 45, 15)
        finally:
            reader2.close(unlink=False)
    finally:
        writer.close(unlink=True)


def test_threaded_seqlock_stress_no_torn_frames(tmp_path: Path) -> None:
    ring_file = tmp_path / "stress.ring"
    w, h = 160, 120
    writer = SharedFrameRing.from_file(ring_file, slot_stride=w * h * 3, create=True)
    reader = SharedFrameRing.attach(file_path=ring_file, read_only=True)

    stop_event = threading.Event()
    errors: list[str] = []
    frames_read = 0

    def _writer_fn() -> None:
        try:
            for k in range(1, 301):
                c0 = k % 251
                c1 = (k * 3) % 251
                c2 = (k * 7) % 251
                arr = np.empty((h, w, 3), dtype=np.uint8)
                arr[:, :, 0] = c0
                arr[:, :, 1] = c1
                arr[:, :, 2] = c2
                writer.write_slot(arr, frame_hash=k)
        finally:
            stop_event.set()

    def _reader_fn() -> None:
        nonlocal frames_read
        while not stop_event.is_set() or frames_read < 10:
            decoded = reader.read_latest(copy=True, decode_image=False)
            if decoded is None:
                continue
            frames_read += 1
            k = decoded.header.frame_hash
            c0 = k % 251
            c1 = (k * 3) % 251
            c2 = (k * 7) % 251
            px = decoded.pixels
            if not (
                np.all(px[:, :, 0] == c0)
                and np.all(px[:, :, 1] == c1)
                and np.all(px[:, :, 2] == c2)
            ):
                errors.append(f"Torn frame detected at seq={decoded.header.seq}, k={k}")
                break

    try:
        wt = threading.Thread(target=_writer_fn)
        rt = threading.Thread(target=_reader_fn)
        rt.start()
        wt.start()
        wt.join(timeout=10.0)
        rt.join(timeout=10.0)
        assert not errors, errors[0]
        assert frames_read >= 10
        final = reader.read_latest(decode_image=False)
        assert final is not None and final.header.frame_hash == 300
    finally:
        reader.close(unlink=False)
        writer.close(unlink=True)


def test_wire_stream_decoder_arbitrary_chunk_splits() -> None:
    pcm_in = np.linspace(-0.75, 0.75, 320, dtype=np.float32)
    stream = (
        encode_json_command("c1", "click", {"x": 0.5, "y": 0.25})
        + encode_json_response("c1", ok=True, result={"clicked": True}, latency_us=42)
        + encode_json_event("human_interrupt", {"reason": "mouse_move", "x": 0.1, "y": 0.2})
        + encode_audio_pcm(987654321, 16000, pcm_in)
    )

    for step in (1, 3, 7, 19):
        decoder = WireStreamDecoder()
        decoded: list[tuple[int, bytes]] = []
        for idx in range(0, len(stream), step):
            decoded.extend(decoder.feed(stream[idx : idx + step]))
        assert len(decoded) == 4
        assert decoded[0][0] == MSG_JSON_COMMAND
        assert decode_json_payload(decoded[0][1]) == {
            "id": "c1",
            "op": "click",
            "params": {"x": 0.5, "y": 0.25},
        }
        assert decoded[1][0] == MSG_JSON_RESPONSE
        assert decode_json_payload(decoded[1][1])["latency_us"] == 42
        assert decoded[2][0] == MSG_JSON_EVENT
        assert decode_json_payload(decoded[2][1])["event"] == "human_interrupt"
        assert decoded[3][0] == MSG_AUDIO_PCM_FRAME
        ts_ns, sr, pcm_out = decode_audio_pcm(decoded[3][1])
        assert ts_ns == 987654321
        assert sr == 16000
        assert pcm_out.dtype == np.float32
        assert np.allclose(pcm_out, pcm_in, atol=1e-7)


def test_asyncio_uds_wire_roundtrip_and_native_bridge_mock() -> None:
    async def _run() -> None:
        with tempfile.TemporaryDirectory(prefix="cr-", dir="/tmp") as tmp_sock_dir:
            sock_dir = Path(tmp_sock_dir)
            sock_path = sock_dir / "echo.sock"

            async def handle_echo(
                reader: asyncio.StreamReader, writer: asyncio.StreamWriter
            ) -> None:
                try:
                    msg_type, payload = await read_wire_frame(reader)
                    assert msg_type == MSG_JSON_COMMAND
                    cmd = decode_json_payload(payload)
                    await write_wire_frame(
                        writer,
                        MSG_JSON_RESPONSE,
                        encode_json_response(cmd["id"], result={"echo": cmd["op"]})[5:],
                    )
                finally:
                    writer.close()
                    await writer.wait_closed()

            server = await asyncio.start_unix_server(handle_echo, path=str(sock_path))
            async with server:
                reader, writer = await asyncio.open_unix_connection(str(sock_path))
                writer.write(encode_json_command("id1", "ping"))
                await writer.drain()
                msg_type, payload = await read_wire_frame(reader)
                assert msg_type == MSG_JSON_RESPONSE
                assert decode_json_payload(payload)["result"] == {"echo": "ping"}
                writer.close()
                await writer.wait_closed()

            daemon_sock = sock_dir / "native.sock"
            shm_name = f"/cr_nat_{os.getpid()}_{time.monotonic_ns() & 0xFFFF:x}"
            w, h = 64, 40
            ring = SharedFrameRing.create_posix(shm_name, slot_stride=w * h * 4)
            seen_ops: list[tuple[str, dict[str, Any]]] = []

            async def handle_daemon(
                reader: asyncio.StreamReader, writer: asyncio.StreamWriter
            ) -> None:
                try:
                    while True:
                        msg_type, payload = await read_wire_frame(reader)
                        if msg_type != MSG_JSON_COMMAND:
                            continue
                        cmd = decode_json_payload(payload)
                        op = cmd["op"]
                        params = cmd["params"]
                        seen_ops.append((op, params))
                        result: dict[str, Any] = {}
                        if op == "doctor":
                            result = {"ok": True, "accessibility_trusted": True}
                        elif op == "start_stream":
                            img = np.full((h, w, 4), 255, dtype=np.uint8)
                            img[:, :, :3] = [10, 20, 30]
                            ring.write_slot(
                                img,
                                pixel_format=PIXEL_FORMAT_BGRA8888,
                                logical_size=(1920, 1080),
                                display_origin=(-1920, 0),
                                frame_hash=555,
                            )
                            writer.write(encode_json_event("frame_ready", {"seq": 1}))
                        elif op == "ax_hit_test":
                            result = {
                                "element": {
                                    "role": "AXButton",
                                    "title": "Submit",
                                    "label": "Submit",
                                    "bbox": [0.4, 0.2, 0.6, 0.3],
                                }
                            }
                        elif op == "ax_snapshot":
                            result = {
                                "app_name": "Finder",
                                "pid": 100,
                                "window_title": "Desktop",
                                "elements": [
                                    {
                                        "role": "AXButton",
                                        "title": "OK",
                                        "bbox": [0.1, 0.1, 0.2, 0.2],
                                    }
                                ],
                            }
                        elif op == "start_audio":
                            writer.write(
                                encode_audio_pcm(
                                    12345,
                                    16000,
                                    np.array([0.1, -0.2, 0.3], dtype=np.float32),
                                )
                            )
                        elif op == "clear_human_override":
                            ring.flags = ring.flags & ~FLAG_HUMAN_OVERRIDE
                        writer.write(encode_json_response(cmd["id"], ok=True, result=result))
                        if op == "set_overlay":
                            ring.flags = ring.flags | FLAG_HUMAN_OVERRIDE
                            writer.write(
                                encode_json_event(
                                    "human_interrupt",
                                    {
                                        "reason": "double_esc",
                                        "x": 0.2,
                                        "y": 0.4,
                                        "timestamp_ns": 999,
                                    },
                                )
                            )
                        await writer.drain()
                except (asyncio.IncompleteReadError, EOFError):
                    pass
                finally:
                    writer.close()
                    await writer.wait_closed()

            daemon_srv = await asyncio.start_unix_server(handle_daemon, path=str(daemon_sock))
            cfg = DaemonConfig(socket_path=str(daemon_sock), shm_name=shm_name)
            bridge = MacOSNativeBridge(cfg, auto_spawn=False)

            frames_seen: list[CapturedFrame] = []
            audio_seen: list[tuple[int, int, np.ndarray]] = []
            interrupts_seen: list[HumanInterruptEvent] = []
            bridge.set_frame_callback(frames_seen.append)
            bridge.set_audio_callback(lambda ts, sr, pcm: audio_seen.append((ts, sr, pcm)))
            bridge.set_interrupt_callback(interrupts_seen.append)

            try:
                async with daemon_srv:
                    try:
                        await bridge.connect()
                        doc = await bridge.doctor()
                        assert doc["ok"] is True

                        await bridge.start_stream(fps=15, width=w, height=h)
                        frame = await bridge.wait_for_frame(timeout_s=1.0)
                        assert frame is not None
                        assert frame.frame_hash == 555
                        assert frame.logical_size == (1920, 1080)
                        assert frame.display_origin == (-1920, 0)

                        await bridge.click(0.5, 0.25)
                        click_params = dict(seen_ops[-1][1])
                        assert click_params["normalized"] is False
                        assert click_params["x"] == pytest.approx(-1920.0 + 0.5 * 1920.0)
                        assert click_params["y"] == pytest.approx(0.25 * 1080.0)

                        await bridge.drag(0.1, 0.2, 0.9, 0.8)
                        drag_params = dict(seen_ops[-1][1])
                        assert drag_params["normalized"] is False
                        assert drag_params["from_x"] == pytest.approx(-1920.0 + 0.1 * 1920.0)
                        assert drag_params["to_y"] == pytest.approx(0.8 * 1080.0)

                        hit = await bridge.ax_hit_test(0.5, 0.25)
                        assert isinstance(hit, AXElement)
                        assert hit.title == "Submit"
                        assert hit.center == pytest.approx((0.5, 0.25))

                        snap = await bridge.ax_snapshot()
                        assert snap.app_name == "Finder"
                        assert len(snap.elements) == 1

                        await bridge.start_audio()
                        await bridge.set_overlay(OverlaySpec(status="Acting", click_point=(0.5, 0.25)))
                        await asyncio.sleep(0.05)

                        assert await bridge.is_human_overridden() is True
                        assert len(interrupts_seen) == 1 and interrupts_seen[0].reason == "double_esc"
                        assert len(audio_seen) == 1 and np.allclose(
                            audio_seen[0][2], [0.1, -0.2, 0.3], atol=1e-6
                        )
                        assert len(frames_seen) >= 1

                        await bridge.clear_human_override()
                        assert await bridge.is_human_overridden() is False
                        await bridge.stop_audio()
                        await bridge.stop_stream()
                    finally:
                        await bridge.close()
            finally:
                probe = SharedFrameRing.attach_posix(shm_name, read_only=True)
                probe.close(unlink=False)
                ring.close(unlink=True)

    asyncio.run(_run())


def test_simulated_bridge_end_to_end_and_factory(tmp_path: Path) -> None:
    async def _run() -> None:
        if sys.platform != "darwin":
            with pytest.raises(BridgeError):
                create_desktop_bridge(DaemonConfig(), simulated=False)

        sim_factory = create_desktop_bridge(
            DaemonConfig(capture_width=640, capture_height=400),
            simulated=True,
        )
        assert isinstance(sim_factory, SimulatedDesktopBridge)

        ring_path = tmp_path / "sim.ring"
        bridge = SimulatedDesktopBridge(width=640, height=400, ring_path=ring_path)
        frames: list[CapturedFrame] = []
        interrupts: list[HumanInterruptEvent] = []
        audio_chunks: list[tuple[int, int, np.ndarray]] = []
        bridge.set_frame_callback(frames.append)
        bridge.set_interrupt_callback(interrupts.append)
        bridge.set_audio_callback(lambda ts, sr, pcm: audio_chunks.append((ts, sr, pcm)))

        try:
            assert await bridge.wait_for_frame(timeout_s=0.02) is None

            await bridge.connect()
            await bridge.start_stream(fps=30, width=640, height=400)
            f0 = await bridge.wait_for_frame(timeout_s=0.5)
            assert f0 is not None
            assert f0.pixel_size == (640, 400)

            snap = await bridge.ax_snapshot()
            assert any(el.title == "Submit" for el in snap.elements)

            search_center = bridge.get_widget_center("Search Input")
            assert search_center is not None
            hit_search = await bridge.ax_hit_test(*search_center)
            assert hit_search is not None and hit_search.role == "AXTextField"

            await bridge.click(*search_center)
            await bridge.type_text("open report")
            assert bridge.text_values["search"] == "open report"

            f1 = await bridge.latest_frame()
            assert f1 is not None
            assert f1.frame_hash != f0.frame_hash
            assert f1.dirty_tile_count > 0
            assert f1.total_tile_count > 0

            submit_center = bridge.get_widget_center("Submit")
            assert submit_center is not None
            await bridge.click(*submit_center)
            assert bridge.submitted_values[-1]["search"] == "open report"
            assert bridge.click_history[-1]["target"] == "Submit"

            msg_center = bridge.get_widget_center("Message")
            assert msg_center is not None
            await bridge.click(*msg_center)
            await bridge.type_text("hello")
            send_center = bridge.get_widget_center("Send")
            assert send_center is not None
            await bridge.click(*send_center)
            assert bridge.sent_messages == ["hello"]

            list_center = bridge.get_widget_center("Items")
            assert list_center is not None
            await bridge.scroll(*list_center, 0.0, -3.0)
            assert bridge.scroll_offset == 3.0

            await bridge.open_app("Notes")
            assert bridge.app_name == "Notes"
            assert "Notes" in bridge.opened_apps

            reader = SharedFrameRing.attach(file_path=ring_path, read_only=True)
            try:
                ring_frame = reader.read_latest()
                latest = await bridge.latest_frame()
                assert ring_frame is not None and latest is not None
                assert ring_frame.header.frame_hash == latest.frame_hash
            finally:
                reader.close(unlink=False)

            await bridge.inject_audio_pcm(np.ones(160, dtype=np.float32), sample_rate=16000)
            assert len(audio_chunks) == 1 and audio_chunks[0][2].shape == (160,)

            evt = await bridge.inject_human_interrupt("key_esc", 0.3, 0.7)
            assert evt.reason == "key_esc"
            assert await bridge.is_human_overridden() is True
            assert len(interrupts) == 1

            with pytest.raises(BridgeError):
                await bridge.click(0.5, 0.5)

            await bridge.clear_human_override()
            assert await bridge.is_human_overridden() is False
            await bridge.click(0.5, 0.5)
        finally:
            await bridge.close()

    asyncio.run(_run())


def test_native_bridge_async_callback_and_autospawn(tmp_path: Path) -> None:
    async def _run() -> None:
        daemon_script = tmp_path / "mock-clickround-mac"
        daemon_script.write_text(
            f"""#!{sys.executable}
import argparse, asyncio, sys
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / "src")!r})
import numpy as np
from clickround.protocol import (
    MSG_JSON_COMMAND, SharedFrameRing, PIXEL_FORMAT_RGB888,
    decode_json_payload, encode_json_event, encode_json_response, read_wire_frame
)

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--shm", required=True)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--height", type=int, default=48)
    args = ap.parse_args()
    ring = SharedFrameRing.create_posix(args.shm, slot_stride=args.width * args.height * 3)
    stop_ev = asyncio.Event()

    async def handle(reader, writer):
        try:
            while True:
                mt, pl = await read_wire_frame(reader)
                if mt != MSG_JSON_COMMAND:
                    continue
                cmd = decode_json_payload(pl)
                op = cmd["op"]
                if op == "start_stream":
                    arr = np.full((args.height, args.width, 3), 42, dtype=np.uint8)
                    ring.write_slot(arr, pixel_format=PIXEL_FORMAT_RGB888, frame_hash=101)
                    writer.write(encode_json_event("frame_ready", {{"seq": 1}}))
                    writer.write(encode_json_response(cmd["id"], ok=True, result={{"streaming": True}}))
                elif op == "ax_hit_test":
                    if cmd["params"].get("x", 0.0) < 1.0:
                        writer.write(encode_json_response(cmd["id"], ok=True, result={{"role": "", "title": "", "bbox": None}}))
                    else:
                        writer.write(encode_json_response(cmd["id"], ok=True, result={{"role": "AXButton", "title": "Go", "bbox": [0.2, 0.2, 0.4, 0.4]}}))
                elif op == "shutdown":
                    writer.write(encode_json_response(cmd["id"], ok=True, result={{"shutting_down": True}}))
                    await writer.drain()
                    stop_ev.set()
                    break
                else:
                    writer.write(encode_json_response(cmd["id"], ok=True, result={{}}))
                await writer.drain()
        except (asyncio.IncompleteReadError, EOFError):
            pass
        finally:
            writer.close()

    srv = await asyncio.start_unix_server(handle, path=args.socket)
    async with srv:
        await stop_ev.wait()
    ring.close(unlink=True)

asyncio.run(main())
""",
            encoding="utf-8",
        )
        daemon_script.chmod(0o755)

        with tempfile.TemporaryDirectory(prefix="cr-", dir="/tmp") as tmp_sock_dir:
            sock_path = Path(tmp_sock_dir) / "s.sock"
            shm_name = f"/cr_sp_{os.getpid()}_{time.monotonic_ns() & 0xFFFF:x}"
            cfg = DaemonConfig(
                socket_path=str(sock_path),
                shm_name=shm_name,
                capture_width=64,
                capture_height=48,
            )
            bridge = MacOSNativeBridge(cfg, binary_path=daemon_script, auto_spawn=True)
            callback_rpc_done = asyncio.Event()

            async def _on_frame(frame: CapturedFrame) -> None:
                # Verify an async callback can invoke another RPC without deadlocking _read_loop
                await bridge.move(0.5, 0.5)
                callback_rpc_done.set()

            bridge.set_frame_callback(_on_frame)
            try:
                await bridge.connect()
                await bridge.start_stream(fps=15, width=64, height=48)
                await asyncio.wait_for(callback_rpc_done.wait(), timeout=2.0)

                empty_hit = await bridge.ax_hit_test(0.0, 0.0)
                assert empty_hit is None

                direct_hit = await bridge.ax_hit_test(0.5, 0.5)
                assert direct_hit is not None and direct_hit.title == "Go"
            finally:
                await bridge.close()

    asyncio.run(_run())


def test_fallback_bridge_linux_diagnostics() -> None:
    async def _run() -> None:
        fb = MacOSFallbackBridge()
        info = await fb.doctor()
        assert info["bridge"] == "macos_fallback"
        assert info["platform"] == sys.platform
        if sys.platform != "darwin":
            with pytest.raises(BridgeError):
                await fb.connect()

    asyncio.run(_run())
