"""Zero-copy POSIX shared-memory frame ring and length-prefixed UDS wire protocol."""

from __future__ import annotations

import asyncio
import hashlib
import json
import mmap
import os
import struct
import threading
import time
from dataclasses import dataclass
from multiprocessing import resource_tracker
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BytesLike = bytes | bytearray | memoryview

try:
    import _posixshmem
except ImportError:  # pragma: no cover
    _posixshmem = None  # type: ignore[assignment]

RING_MAGIC = 0x524B4C43
RING_VERSION = 1
RING_SLOT_COUNT = 3
RING_HEADER_SIZE = 64
SLOT_HEADER_SIZE = 64
RING_TOTAL_HEADER_BYTES = 256

FLAG_HUMAN_OVERRIDE = 1
FLAG_STREAM_RUNNING = 2

PIXEL_FORMAT_RGB888 = 1
PIXEL_FORMAT_BGRA8888 = 2

RING_HEADER_STRUCT = struct.Struct("<IIIIQII32s")
SLOT_HEADER_STRUCT = struct.Struct("<QQIIIIiiQIIII")
WIRE_HEADER_STRUCT = struct.Struct("<IB")
AUDIO_HEADER_STRUCT = struct.Struct("<QII")
_U32_STRUCT = struct.Struct("<I")
_U64_STRUCT = struct.Struct("<Q")

assert RING_HEADER_STRUCT.size == RING_HEADER_SIZE
assert SLOT_HEADER_STRUCT.size == SLOT_HEADER_SIZE
assert WIRE_HEADER_STRUCT.size == 5
assert AUDIO_HEADER_STRUCT.size == 16

MSG_JSON_COMMAND = 0x01
MSG_JSON_RESPONSE = 0x02
MSG_JSON_EVENT = 0x03
MSG_AUDIO_PCM_FRAME = 0x04

CLICKROUND_EVENT_MAGIC = 0x434C_4B52_5359_4E54
MAX_WIRE_PAYLOAD_BYTES = 64 * 1024 * 1024

_HEADER_WRITE_SEQ_OFFSET = 16
_HEADER_LATEST_SLOT_OFFSET = 24
_HEADER_FLAGS_OFFSET = 28


def _normalize_shm_name(name: str) -> str:
    stripped = name.strip("/")
    if not stripped:
        raise ValueError(f"Invalid POSIX shared memory name: {name!r}")
    return f"/{stripped}"


def _pixel_channels(pixel_format: int) -> int:
    if pixel_format == PIXEL_FORMAT_RGB888:
        return 3
    if pixel_format == PIXEL_FORMAT_BGRA8888:
        return 4
    raise ValueError(f"Unsupported pixel_format: {pixel_format}")


def compute_pixel_hash(width: int, height: int, pixel_format: int, raw_bytes: BytesLike) -> int:
    """Compute a deterministic 63-bit frame content hash."""
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(f"{width}x{height}:{pixel_format}:".encode("ascii"))
    hasher.update(raw_bytes)
    return int.from_bytes(hasher.digest(), "little") & ((1 << 63) - 1)


@dataclass(slots=True)
class RingHeader:
    """Header at byte offset 0 of the shared-memory frame ring."""

    magic: int
    version: int
    slot_count: int
    slot_stride: int
    write_seq: int
    latest_slot: int
    flags: int
    reserved: bytes = b"\x00" * 32

    def pack(self) -> bytes:
        res = self.reserved[:32].ljust(32, b"\x00")
        return RING_HEADER_STRUCT.pack(
            self.magic,
            self.version,
            self.slot_count,
            self.slot_stride,
            self.write_seq,
            self.latest_slot,
            self.flags,
            res,
        )

    @classmethod
    def unpack(cls, buf: BytesLike, offset: int = 0) -> RingHeader:
        return cls(*RING_HEADER_STRUCT.unpack_from(buf, offset))


@dataclass(slots=True)
class SlotHeader:
    """Per-slot metadata at byte offset ``64 + slot * 64``."""

    seq: int
    timestamp_ns: int
    width: int
    height: int
    logical_width: int
    logical_height: int
    display_origin_x: int
    display_origin_y: int
    frame_hash: int
    dirty_tile_count: int
    total_tile_count: int
    pixel_format: int
    reserved: int = 0

    def pack(self) -> bytes:
        return SLOT_HEADER_STRUCT.pack(
            self.seq,
            self.timestamp_ns,
            self.width,
            self.height,
            self.logical_width,
            self.logical_height,
            self.display_origin_x,
            self.display_origin_y,
            self.frame_hash,
            self.dirty_tile_count,
            self.total_tile_count,
            self.pixel_format,
            self.reserved,
        )

    @classmethod
    def unpack(cls, buf: BytesLike, offset: int = 0) -> SlotHeader:
        return cls(*SLOT_HEADER_STRUCT.unpack_from(buf, offset))


@dataclass(slots=True)
class DecodedFrame:
    """Frame decoded from the latest committed shared-memory slot."""

    header: SlotHeader
    pixels: np.ndarray
    image: Image.Image | None


class SharedFrameRing:
    """Triple-buffered seqlock shared-memory frame ring matching ``SharedFrameRing.swift``."""

    def __init__(
        self,
        mm: mmap.mmap,
        size: int,
        *,
        name: str | None = None,
        file_path: Path | None = None,
        read_only: bool = False,
        fd: int | None = None,
    ) -> None:
        self._mmap = mm
        self._buf = memoryview(mm)
        self._size = size
        self._name = name
        self._file_path = file_path
        self._read_only = read_only
        self._fd = fd
        self._closed = False
        self._write_lock = threading.Lock()

        hdr = self.read_ring_header()
        if hdr.magic != RING_MAGIC:
            raise ValueError(f"Invalid ring magic: 0x{hdr.magic:08X} (expected 0x{RING_MAGIC:08X})")
        if hdr.version != RING_VERSION:
            raise ValueError(f"Unsupported ring version: {hdr.version}")
        if hdr.slot_count < 1 or hdr.slot_count > RING_SLOT_COUNT:
            raise ValueError(f"Invalid slot_count: {hdr.slot_count}")
        required_bytes = RING_TOTAL_HEADER_BYTES + hdr.slot_count * hdr.slot_stride
        if size < required_bytes:
            raise ValueError(f"Ring mapping too small ({size} < {required_bytes})")
        self._slot_count = hdr.slot_count
        self._slot_stride = hdr.slot_stride

    @classmethod
    def create(
        cls,
        name: str | None = None,
        *,
        slot_stride: int,
        slot_count: int = RING_SLOT_COUNT,
        file_path: Path | None = None,
        unlink_existing: bool = True,
    ) -> SharedFrameRing:
        if file_path is not None:
            return cls.from_file(
                file_path,
                slot_stride=slot_stride,
                slot_count=slot_count,
                create=True,
                read_only=False,
            )
        if name is None:
            name = f"/cr_{os.getpid()}_{time.monotonic_ns() & 0xFFFFFFFF:x}"
        return cls.create_posix(
            name,
            slot_stride=slot_stride,
            slot_count=slot_count,
            unlink_existing=unlink_existing,
        )

    @classmethod
    def attach(
        cls,
        name: str | None = None,
        *,
        file_path: Path | None = None,
        read_only: bool = True,
    ) -> SharedFrameRing:
        if file_path is not None:
            return cls.from_file(file_path, create=False, read_only=read_only)
        if name is None:
            raise ValueError("Either name or file_path must be provided to attach()")
        return cls.attach_posix(name, read_only=read_only)

    @classmethod
    def create_posix(
        cls,
        name: str,
        slot_stride: int,
        *,
        slot_count: int = RING_SLOT_COUNT,
        unlink_existing: bool = True,
    ) -> SharedFrameRing:
        if slot_stride <= 0:
            raise ValueError("slot_stride must be positive")
        if not 1 <= slot_count <= RING_SLOT_COUNT:
            raise ValueError(f"slot_count must be in [1, {RING_SLOT_COUNT}]")
        norm_name = _normalize_shm_name(name)
        total_bytes = RING_TOTAL_HEADER_BYTES + slot_count * slot_stride

        if _posixshmem is not None:
            if unlink_existing:
                try:
                    _posixshmem.shm_unlink(norm_name)
                except FileNotFoundError:
                    pass
            fd = _posixshmem.shm_open(norm_name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            try:
                os.ftruncate(fd, total_bytes)
                mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_WRITE)
            except Exception:
                os.close(fd)
                try:
                    _posixshmem.shm_unlink(norm_name)
                except FileNotFoundError:
                    pass
                raise
            os.close(fd)
            cls._init_region(mm, slot_count=slot_count, slot_stride=slot_stride)
            return cls(mm, total_bytes, name=norm_name, read_only=False)

        from multiprocessing.shared_memory import SharedMemory

        bare = norm_name.lstrip("/")
        if unlink_existing:
            try:
                old = SharedMemory(name=bare, create=False)
                old.close()
                old.unlink()
            except FileNotFoundError:
                pass
        shm = SharedMemory(name=bare, create=True, size=total_bytes)
        resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
        mm = shm._mmap  # type: ignore[attr-defined]
        shm._mmap = None  # type: ignore[attr-defined]
        shm._buf = None  # type: ignore[attr-defined]
        cls._init_region(mm, slot_count=slot_count, slot_stride=slot_stride)
        return cls(mm, total_bytes, name=norm_name, read_only=False)

    @classmethod
    def attach_posix(cls, name: str, *, read_only: bool = True) -> SharedFrameRing:
        norm_name = _normalize_shm_name(name)
        if _posixshmem is not None:
            flags = os.O_RDONLY if read_only else os.O_RDWR
            fd = _posixshmem.shm_open(norm_name, flags, 0o600)
            try:
                size = os.fstat(fd).st_size
                access = mmap.ACCESS_READ if read_only else mmap.ACCESS_WRITE
                mm = mmap.mmap(fd, size, access=access)
            finally:
                os.close(fd)
            return cls(mm, size, name=norm_name, read_only=read_only)

        from multiprocessing.shared_memory import SharedMemory

        shm = SharedMemory(name=norm_name.lstrip("/"), create=False)
        resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
        mm = shm._mmap  # type: ignore[attr-defined]
        size = shm.size
        shm._mmap = None  # type: ignore[attr-defined]
        shm._buf = None  # type: ignore[attr-defined]
        return cls(mm, size, name=norm_name, read_only=read_only)

    @classmethod
    def from_file(
        cls,
        path: Path,
        *,
        slot_stride: int | None = None,
        slot_count: int = RING_SLOT_COUNT,
        create: bool = False,
        read_only: bool = False,
    ) -> SharedFrameRing:
        file_path = Path(path)
        if create:
            if read_only:
                raise ValueError("Cannot pass read_only=True when create=True")
            if slot_stride is None or slot_stride <= 0:
                raise ValueError("Positive slot_stride is required when create=True")
            if not 1 <= slot_count <= RING_SLOT_COUNT:
                raise ValueError(f"slot_count must be in [1, {RING_SLOT_COUNT}]")
            file_path.parent.mkdir(parents=True, exist_ok=True)
            total_bytes = RING_TOTAL_HEADER_BYTES + slot_count * slot_stride
            fd = os.open(file_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                os.ftruncate(fd, total_bytes)
                mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_WRITE)
            except Exception:
                os.close(fd)
                raise
            os.close(fd)
            cls._init_region(mm, slot_count=slot_count, slot_stride=slot_stride)
            return cls(mm, total_bytes, file_path=file_path, read_only=False)

        flags = os.O_RDONLY if read_only else os.O_RDWR
        fd = os.open(file_path, flags)
        try:
            size = os.fstat(fd).st_size
            access = mmap.ACCESS_READ if read_only else mmap.ACCESS_WRITE
            mm = mmap.mmap(fd, size, access=access)
        finally:
            os.close(fd)
        return cls(mm, size, file_path=file_path, read_only=read_only)

    @staticmethod
    def _init_region(mm: mmap.mmap, *, slot_count: int, slot_stride: int) -> None:
        header = RingHeader(
            magic=RING_MAGIC,
            version=RING_VERSION,
            slot_count=slot_count,
            slot_stride=slot_stride,
            write_seq=0,
            latest_slot=0,
            flags=0,
        )
        mm[0:RING_HEADER_SIZE] = header.pack()
        mm[RING_HEADER_SIZE:RING_TOTAL_HEADER_BYTES] = b"\x00" * (
            RING_TOTAL_HEADER_BYTES - RING_HEADER_SIZE
        )

    @property
    def name(self) -> str | None:
        return self._name

    @property
    def file_path(self) -> Path | None:
        return self._file_path

    @property
    def slot_count(self) -> int:
        return self._slot_count

    @property
    def slot_stride(self) -> int:
        return self._slot_stride

    @property
    def write_seq(self) -> int:
        return _U64_STRUCT.unpack_from(self._buf, _HEADER_WRITE_SEQ_OFFSET)[0]

    @property
    def latest_slot(self) -> int:
        return _U32_STRUCT.unpack_from(self._buf, _HEADER_LATEST_SLOT_OFFSET)[0]

    @property
    def flags(self) -> int:
        return _U32_STRUCT.unpack_from(self._buf, _HEADER_FLAGS_OFFSET)[0]

    @flags.setter
    def flags(self, value: int) -> None:
        if self._read_only:
            raise PermissionError("SharedFrameRing is attached read-only")
        _U32_STRUCT.pack_into(self._buf, _HEADER_FLAGS_OFFSET, value)

    def read_ring_header(self) -> RingHeader:
        return RingHeader.unpack(self._buf, 0)

    def write_slot(
        self,
        pixels: np.ndarray | Image.Image | BytesLike,
        *,
        width: int | None = None,
        height: int | None = None,
        pixel_format: int = PIXEL_FORMAT_RGB888,
        timestamp_ns: int | None = None,
        logical_size: tuple[int, int] | None = None,
        display_origin: tuple[int, int] = (0, 0),
        frame_hash: int | None = None,
        dirty_tile_count: int = 0,
        total_tile_count: int = 0,
        reserved: int = 0,
    ) -> SlotHeader:
        if self._read_only:
            raise PermissionError("SharedFrameRing is attached read-only")
        channels = _pixel_channels(pixel_format)

        raw_mv: memoryview
        if isinstance(pixels, Image.Image):
            if pixel_format == PIXEL_FORMAT_RGB888:
                img = pixels if pixels.mode == "RGB" else pixels.convert("RGB")
                raw_bytes = img.tobytes()
            else:
                img = pixels if pixels.mode == "RGBA" else pixels.convert("RGBA")
                raw_bytes = img.tobytes("raw", "BGRA")
            width, height = img.size
            raw_mv = memoryview(raw_bytes)
        elif isinstance(pixels, np.ndarray):
            if pixels.ndim != 3 or pixels.shape[2] != channels:
                raise ValueError(
                    f"Expected shape (H, W, {channels}) for pixel_format={pixel_format}, "
                    f"got {pixels.shape}"
                )
            if pixels.dtype != np.uint8:
                raise ValueError(f"Expected uint8 array, got {pixels.dtype}")
            height, width = int(pixels.shape[0]), int(pixels.shape[1])
            contig = np.ascontiguousarray(pixels)
            raw_mv = memoryview(contig).cast("B")
        else:
            if width is None or height is None:
                raise ValueError("width and height are required when writing raw pixel bytes")
            raw_mv = memoryview(pixels).cast("B")

        expected_bytes = int(width) * int(height) * channels
        if len(raw_mv) != expected_bytes:
            raise ValueError(f"Expected {expected_bytes} pixel bytes, got {len(raw_mv)}")
        if expected_bytes > self._slot_stride:
            raise ValueError(
                f"Frame requires {expected_bytes} bytes, exceeding slot_stride={self._slot_stride}"
            )

        ts = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
        logical_w, logical_h = logical_size if logical_size is not None else (int(width), int(height))
        fhash = (
            compute_pixel_hash(int(width), int(height), pixel_format, raw_mv)
            if frame_hash is None
            else int(frame_hash)
        )

        with self._write_lock:
            ring_hdr = self.read_ring_header()
            next_seq = ring_hdr.write_seq + 1
            slot = (
                (ring_hdr.latest_slot + 1) % self._slot_count
                if ring_hdr.write_seq > 0
                else 0
            )
            slot_hdr_offset = RING_HEADER_SIZE + slot * SLOT_HEADER_SIZE
            pixel_offset = RING_TOTAL_HEADER_BYTES + slot * self._slot_stride

            _U64_STRUCT.pack_into(self._buf, slot_hdr_offset, 0)
            self._buf[pixel_offset : pixel_offset + expected_bytes] = raw_mv

            slot_hdr = SlotHeader(
                seq=next_seq,
                timestamp_ns=ts,
                width=int(width),
                height=int(height),
                logical_width=int(logical_w),
                logical_height=int(logical_h),
                display_origin_x=int(display_origin[0]),
                display_origin_y=int(display_origin[1]),
                frame_hash=fhash,
                dirty_tile_count=int(dirty_tile_count),
                total_tile_count=int(total_tile_count),
                pixel_format=pixel_format,
                reserved=int(reserved),
            )
            self._buf[slot_hdr_offset : slot_hdr_offset + SLOT_HEADER_SIZE] = slot_hdr.pack()
            _U32_STRUCT.pack_into(self._buf, _HEADER_LATEST_SLOT_OFFSET, slot)
            _U64_STRUCT.pack_into(self._buf, _HEADER_WRITE_SEQ_OFFSET, next_seq)
            return slot_hdr

    def read_latest(
        self,
        *,
        copy: bool = True,
        decode_image: bool = True,
        min_seq: int | None = None,
        max_retries: int = 32,
    ) -> DecodedFrame | None:
        for _ in range(max_retries):
            ring_hdr = self.read_ring_header()
            if ring_hdr.magic != RING_MAGIC or ring_hdr.version != RING_VERSION:
                raise ValueError("Corrupted RingHeader magic/version")
            write_seq_1 = ring_hdr.write_seq
            if write_seq_1 == 0:
                return None
            if min_seq is not None and write_seq_1 < min_seq:
                return None
            slot = ring_hdr.latest_slot
            if not (0 <= slot < self._slot_count):
                continue

            slot_hdr_offset = RING_HEADER_SIZE + slot * SLOT_HEADER_SIZE
            hdr = SlotHeader.unpack(self._buf, slot_hdr_offset)
            if hdr.seq == 0 or hdr.seq != write_seq_1:
                continue
            if hdr.width == 0 or hdr.height == 0:
                continue

            channels = _pixel_channels(hdr.pixel_format)
            nbytes = hdr.width * hdr.height * channels
            pixel_offset = RING_TOTAL_HEADER_BYTES + slot * self._slot_stride
            if nbytes > self._slot_stride or pixel_offset + nbytes > self._size:
                continue

            raw_view = np.frombuffer(
                self._buf,
                dtype=np.uint8,
                count=nbytes,
                offset=pixel_offset,
            ).reshape((hdr.height, hdr.width, channels))
            pixels = np.array(raw_view, copy=True) if copy else raw_view

            slot_seq_after = _U64_STRUCT.unpack_from(self._buf, slot_hdr_offset)[0]
            write_seq_after = _U64_STRUCT.unpack_from(self._buf, _HEADER_WRITE_SEQ_OFFSET)[0]
            if slot_seq_after == 0 or slot_seq_after != hdr.seq or write_seq_after != write_seq_1:
                del raw_view
                del pixels
                continue

            image: Image.Image | None = None
            if decode_image:
                if hdr.pixel_format == PIXEL_FORMAT_RGB888:
                    image = Image.fromarray(pixels, mode="RGB")
                else:
                    image = Image.frombuffer(
                        "RGB",
                        (hdr.width, hdr.height),
                        pixels,
                        "raw",
                        "BGRX",
                        0,
                        1,
                    )
            del raw_view
            return DecodedFrame(header=hdr, pixels=pixels, image=image)
        return None

    def close(self, unlink: bool = False) -> None:
        if not self._closed:
            self._buf.release()
            self._mmap.close()
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
            self._closed = True
        if unlink:
            if self._name is not None:
                if _posixshmem is not None:
                    try:
                        _posixshmem.shm_unlink(self._name)
                    except FileNotFoundError:
                        pass
                else:  # pragma: no cover
                    from multiprocessing.shared_memory import SharedMemory

                    try:
                        shm = SharedMemory(name=self._name.lstrip("/"), create=False)
                        shm.close()
                        shm.unlink()
                    except FileNotFoundError:
                        pass
            if self._file_path is not None:
                try:
                    self._file_path.unlink()
                except FileNotFoundError:
                    pass

    def __enter__(self) -> SharedFrameRing:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(unlink=False)


def encode_wire_frame(msg_type: int, payload: BytesLike) -> bytes:
    """Encode a length-prefixed UDS wire frame ``[u32_le len][u8 type][payload]``."""
    if not (0 <= msg_type <= 0xFF):
        raise ValueError(f"Invalid msg_type: {msg_type}")
    mv = memoryview(payload).cast("B")
    if len(mv) > MAX_WIRE_PAYLOAD_BYTES:
        raise ValueError(f"Payload exceeds MAX_WIRE_PAYLOAD_BYTES ({len(mv)})")
    return WIRE_HEADER_STRUCT.pack(len(mv), msg_type) + bytes(mv)


def encode_json_command(cmd_id: str, op: str, params: dict[str, Any] | None = None) -> bytes:
    """Encode a ``MSG_JSON_COMMAND`` wire frame."""
    body = json.dumps(
        {"id": cmd_id, "op": op, "params": params or {}},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return encode_wire_frame(MSG_JSON_COMMAND, body)


def encode_json_response(
    cmd_id: str,
    *,
    ok: bool = True,
    result: dict[str, Any] | None = None,
    error: str | None = None,
    latency_us: int = 0,
) -> bytes:
    """Encode a ``MSG_JSON_RESPONSE`` wire frame."""
    body = json.dumps(
        {
            "id": cmd_id,
            "ok": ok,
            "result": result,
            "error": error,
            "latency_us": latency_us,
        },
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return encode_wire_frame(MSG_JSON_RESPONSE, body)


def encode_json_event(event: str, data: dict[str, Any] | None = None) -> bytes:
    """Encode a ``MSG_JSON_EVENT`` wire frame."""
    body = json.dumps(
        {"event": event, "data": data or {}},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return encode_wire_frame(MSG_JSON_EVENT, body)


def encode_audio_pcm(
    timestamp_ns: int,
    sample_rate: int,
    samples: np.ndarray | BytesLike,
) -> bytes:
    """Encode a ``MSG_AUDIO_PCM_FRAME`` containing little-endian float32 PCM samples."""
    if isinstance(samples, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(samples, dtype="<f4")
    else:
        arr = np.ascontiguousarray(np.asarray(samples, dtype="<f4")).reshape(-1)
    header = AUDIO_HEADER_STRUCT.pack(int(timestamp_ns), int(sample_rate), int(arr.size))
    return encode_wire_frame(MSG_AUDIO_PCM_FRAME, header + arr.tobytes())


def decode_audio_pcm(payload: BytesLike) -> tuple[int, int, np.ndarray]:
    """Decode a ``MSG_AUDIO_PCM_FRAME`` payload into ``(timestamp_ns, sample_rate, samples)``."""
    mv = memoryview(payload).cast("B")
    if len(mv) < AUDIO_HEADER_STRUCT.size:
        raise ValueError(f"Audio payload truncated: {len(mv)} bytes")
    timestamp_ns, sample_rate, num_samples = AUDIO_HEADER_STRUCT.unpack_from(mv, 0)
    expected = AUDIO_HEADER_STRUCT.size + num_samples * 4
    if len(mv) != expected:
        raise ValueError(f"Audio payload size mismatch: expected {expected}, got {len(mv)}")
    samples = np.frombuffer(
        mv,
        dtype="<f4",
        count=num_samples,
        offset=AUDIO_HEADER_STRUCT.size,
    ).astype(np.float32, copy=True)
    return timestamp_ns, sample_rate, samples


def decode_json_payload(payload: BytesLike) -> dict[str, Any]:
    """Decode a UTF-8 JSON object from a wire payload."""
    parsed = json.loads(bytes(memoryview(payload)).decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Wire JSON payload must decode to an object")
    return parsed


class WireStreamDecoder:
    """Incremental parser for chunked UDS byte streams."""

    def __init__(self, max_payload_bytes: int = MAX_WIRE_PAYLOAD_BYTES) -> None:
        self._buf = bytearray()
        self._max_payload_bytes = max_payload_bytes

    def feed(self, chunk: BytesLike) -> list[tuple[int, bytes]]:
        if chunk:
            self._buf.extend(memoryview(chunk).cast("B"))
        frames: list[tuple[int, bytes]] = []
        offset = 0
        buf_len = len(self._buf)
        while buf_len - offset >= WIRE_HEADER_STRUCT.size:
            payload_len, msg_type = WIRE_HEADER_STRUCT.unpack_from(self._buf, offset)
            if payload_len > self._max_payload_bytes:
                raise ValueError(f"Wire frame payload too large: {payload_len}")
            frame_end = offset + WIRE_HEADER_STRUCT.size + payload_len
            if buf_len < frame_end:
                break
            payload = bytes(self._buf[offset + WIRE_HEADER_STRUCT.size : frame_end])
            frames.append((msg_type, payload))
            offset = frame_end
        if offset:
            del self._buf[:offset]
        return frames


async def write_wire_frame(
    writer: asyncio.StreamWriter,
    msg_type: int,
    payload: BytesLike,
) -> None:
    """Write a complete wire frame to an asyncio stream and flush."""
    writer.write(encode_wire_frame(msg_type, payload))
    await writer.drain()


async def read_wire_frame(
    reader: asyncio.StreamReader,
    *,
    max_payload_bytes: int = MAX_WIRE_PAYLOAD_BYTES,
) -> tuple[int, bytes]:
    """Read a single wire frame from an asyncio stream."""
    header = await reader.readexactly(WIRE_HEADER_STRUCT.size)
    payload_len, msg_type = WIRE_HEADER_STRUCT.unpack(header)
    if payload_len > max_payload_bytes:
        raise ValueError(f"Wire frame payload too large: {payload_len}")
    payload = await reader.readexactly(payload_len) if payload_len else b""
    return msg_type, payload
