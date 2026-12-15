"""Streaming ASR protocol, optional Apple Silicon / cloud adapters, and deterministic mock."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib.util
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from scipy import signal

from clickround.audio.ring_buffer import EnergyVAD, _to_mono_float32
from clickround.config import VoiceConfig


@dataclass(slots=True)
class TranscriptEvent:
    """Incremental or finalized transcript update emitted by a streaming ASR backend."""

    text: str
    is_final: bool
    stable_prefix: str = ""
    draft_suffix: str = ""
    stability_score: float = 0.0
    audio_cursor_ms: float = 0.0
    latency_ms: float = 0.0


@runtime_checkable
class StreamingASR(Protocol):
    """Unified async interface for streaming speech-to-text backends."""

    async def start(self) -> None: ...

    async def feed_audio(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[TranscriptEvent]: ...

    async def flush(self) -> TranscriptEvent | None: ...

    async def reset(self) -> None: ...

    async def close(self) -> None: ...


def _resample_audio(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if samples.size == 0 or src_rate == dst_rate:
        return samples.astype(np.float32, copy=False)
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Sample rates must be positive, got {src_rate} -> {dst_rate}")
    g = math.gcd(int(dst_rate), int(src_rate))
    up = int(dst_rate) // g
    down = int(src_rate) // g
    resampled = signal.resample_poly(samples.astype(np.float64, copy=False), up, down)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    if samples.size == 0:
        return b""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = np.rint(clipped * 32767.0).astype("<i2")
    return pcm16.tobytes()


def _join_tokens(tokens: Sequence[Any]) -> str:
    parts: list[str] = []
    for tok in tokens:
        if isinstance(tok, str):
            parts.append(tok)
        elif hasattr(tok, "text"):
            parts.append(str(tok.text))
        else:
            parts.append(str(tok))
    return "".join(parts)


class ParakeetMLXASR:
    """Streaming Parakeet-TDT adapter backed by ``parakeet-mlx`` on Apple Silicon."""

    DEFAULT_MODEL_ID = "mlx-community/parakeet-tdt-0.6b-v3"

    def __init__(
        self,
        model_id: str | None = None,
        *,
        context_size: tuple[int, int] = (256, 256),
        depth: int = 1,
        sample_rate: int = 16000,
    ) -> None:
        self.model_id = model_id or self.DEFAULT_MODEL_ID
        self.context_size = (int(context_size[0]), int(context_size[1]))
        self.depth = int(depth)
        self.sample_rate = int(sample_rate)

        self._mx: Any = None
        self._model: Any = None
        self._stream_cm: Any = None
        self._transcriber: Any = None
        self._target_sample_rate = self.sample_rate
        self._started = False
        self._audio_cursor_ms = 0.0
        self._last_text = ""

    def _open_stream(self) -> None:
        assert self._model is not None
        try:
            self._stream_cm = self._model.transcribe_stream(
                context_size=self.context_size,
                depth=self.depth,
            )
        except TypeError:
            self._stream_cm = self._model.transcribe_stream(context_size=self.context_size)
        self._transcriber = self._stream_cm.__enter__()

    def _close_stream(self) -> None:
        if self._stream_cm is not None:
            with contextlib.suppress(Exception):
                self._stream_cm.__exit__(None, None, None)
        self._stream_cm = None
        self._transcriber = None

    async def start(self) -> None:
        try:
            import parakeet_mlx
        except ImportError as exc:
            raise ImportError(
                "ParakeetMLXASR requires `parakeet-mlx` on Apple Silicon. "
                "Install with: pip install 'clickround[voice]' "
                "(or use `asr_backend='mock'`, `'deepgram'`, or `'openai-realtime'`)."
            ) from exc

        try:
            import mlx.core as mx
        except ImportError:
            mx = None
        self._mx = mx

        self._model = await asyncio.to_thread(parakeet_mlx.from_pretrained, self.model_id)
        preproc = getattr(self._model, "preprocessor_config", None)
        self._target_sample_rate = int(getattr(preproc, "sample_rate", self.sample_rate))
        await asyncio.to_thread(self._open_stream)
        self._started = True
        self._audio_cursor_ms = 0.0
        self._last_text = ""

    def _feed_sync(self, chunk: np.ndarray) -> Any:
        assert self._transcriber is not None
        payload = self._mx.array(chunk) if self._mx is not None else chunk
        self._transcriber.add_audio(payload)
        return self._transcriber.result

    async def feed_audio(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[TranscriptEvent]:
        if not self._started or self._transcriber is None:
            raise RuntimeError("ParakeetMLXASR is not started; call start() first")
        arr = _to_mono_float32(samples)
        if arr.size == 0:
            return []
        chunk = _resample_audio(arr, int(sample_rate), self._target_sample_rate)
        t0 = time.perf_counter()
        result = await asyncio.to_thread(self._feed_sync, chunk)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._audio_cursor_ms += (float(chunk.size) / float(self._target_sample_rate)) * 1000.0

        finalized = list(getattr(result, "finalized_tokens", ()) or ())
        draft = list(getattr(result, "draft_tokens", ()) or ())
        stable_prefix = _join_tokens(finalized).strip()
        draft_suffix = _join_tokens(draft).strip()
        raw_text = getattr(result, "text", None)
        text = (
            str(raw_text).strip()
            if raw_text is not None
            else " ".join(p for p in (stable_prefix, draft_suffix) if p).strip()
        )
        total_tokens = len(finalized) + len(draft)
        stability = float(len(finalized) / total_tokens) if total_tokens > 0 else 0.0

        if not text:
            return []
        self._last_text = text
        return [
            TranscriptEvent(
                text=text,
                is_final=False,
                stable_prefix=stable_prefix,
                draft_suffix=draft_suffix,
                stability_score=stability,
                audio_cursor_ms=self._audio_cursor_ms,
                latency_ms=latency_ms,
            )
        ]

    async def flush(self) -> TranscriptEvent | None:
        if not self._started:
            return None
        t0 = time.perf_counter()
        text = self._last_text
        if self._transcriber is not None:
            res = getattr(self._transcriber, "result", None)
            if res is not None and getattr(res, "text", None):
                text = str(res.text).strip()
        await asyncio.to_thread(self._close_stream)
        if self._model is not None:
            await asyncio.to_thread(self._open_stream)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._last_text = ""
        if not text:
            return None
        return TranscriptEvent(
            text=text,
            is_final=True,
            stable_prefix=text,
            draft_suffix="",
            stability_score=1.0,
            audio_cursor_ms=self._audio_cursor_ms,
            latency_ms=latency_ms,
        )

    async def reset(self) -> None:
        self._audio_cursor_ms = 0.0
        self._last_text = ""
        if self._started and self._model is not None:
            await asyncio.to_thread(self._close_stream)
            await asyncio.to_thread(self._open_stream)

    async def close(self) -> None:
        self._started = False
        await asyncio.to_thread(self._close_stream)
        self._model = None
        self._mx = None


class KyutaiSTTASR:
    """Streaming Kyutai STT adapter using ``moshi_mlx`` and 80ms (1920-sample) ``rustymimi`` frames."""

    DEFAULT_MODEL_ID = "kyutai/stt-1b-en_fr-mlx"
    MIMI_SAMPLE_RATE = 24000
    MIMI_FRAME_SAMPLES = 1920

    def __init__(
        self,
        model_id: str | None = None,
        *,
        sample_rate: int = 16000,
        max_steps: int = 4096,
        eou_vad_threshold: float = 0.5,
    ) -> None:
        self.model_id = model_id or self.DEFAULT_MODEL_ID
        self.sample_rate = int(sample_rate)
        self.max_steps = int(max_steps)
        self.eou_vad_threshold = float(eou_vad_threshold)

        self._mx: Any = None
        self._mimi: Any = None
        self._gen: Any = None
        self._text_tokenizer: Any = None
        self._pad_token_id = 0
        self._ep_token_id = 3
        self._started = False
        self._pcm_24k_buf = np.empty(0, dtype=np.float32)
        self._pieces: list[str] = []
        self._audio_cursor_ms = 0.0

    def _push_mimi_frames(self, samples: np.ndarray, sample_rate: int) -> list[np.ndarray]:
        resampled = _resample_audio(samples, int(sample_rate), self.MIMI_SAMPLE_RATE)
        if resampled.size == 0:
            return []
        if self._pcm_24k_buf.size > 0:
            self._pcm_24k_buf = np.concatenate((self._pcm_24k_buf, resampled))
        else:
            self._pcm_24k_buf = resampled
        frames: list[np.ndarray] = []
        offset = 0
        total = int(self._pcm_24k_buf.size)
        while total - offset >= self.MIMI_FRAME_SAMPLES:
            frames.append(
                np.ascontiguousarray(
                    self._pcm_24k_buf[offset : offset + self.MIMI_FRAME_SAMPLES],
                    dtype=np.float32,
                )
            )
            offset += self.MIMI_FRAME_SAMPLES
        self._pcm_24k_buf = (
            np.ascontiguousarray(self._pcm_24k_buf[offset:], dtype=np.float32)
            if offset < total
            else np.empty(0, dtype=np.float32)
        )
        return frames

    def _load_sync(self) -> None:
        import mlx.core as mx
        import moshi_mlx
        import rustymimi
        import sentencepiece
        from huggingface_hub import hf_hub_download

        local_dir = Path(self.model_id)

        def _resolve(filename: str) -> str:
            if local_dir.is_dir() and (local_dir / filename).exists():
                return str(local_dir / filename)
            return hf_hub_download(self.model_id, filename)

        cfg_path = _resolve("config.json")
        raw_cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        lm_cfg = moshi_mlx.models.LmConfig.from_config_dict(raw_cfg)

        weights_name = raw_cfg.get("moshi_name", "model.safetensors")
        mimi_name = raw_cfg.get("mimi_name", "mimi-pytorch-e351c8d8@125.safetensors")
        tok_name = raw_cfg.get("tokenizer_name", "tokenizer_en_fr_audio_8000.model")

        model = moshi_mlx.models.Lm(lm_cfg)
        model.set_dtype(mx.bfloat16)
        model.load_weights(_resolve(weights_name), strict=True)
        model.warmup()

        num_codebooks = int(getattr(lm_cfg, "other_codebooks", 8))
        mimi = rustymimi.Tokenizer(_resolve(mimi_name), num_codebooks=num_codebooks)
        text_tok = sentencepiece.SentencePieceProcessor(_resolve(tok_name))

        gen = moshi_mlx.models.LmGen(
            model=model,
            max_steps=self.max_steps,
            text_sampler=moshi_mlx.utils.Sampler(temp=0.0),
            audio_sampler=moshi_mlx.utils.Sampler(temp=0.0),
            check=False,
        )

        self._mx = mx
        self._mimi = mimi
        self._gen = gen
        self._text_tokenizer = text_tok
        self._pad_token_id = int(raw_cfg.get("text_padding_id", 0))
        self._ep_token_id = int(raw_cfg.get("text_ep_id", 3))

    async def start(self) -> None:
        try:
            import moshi_mlx  # noqa: F401
            import rustymimi  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "KyutaiSTTASR requires `moshi-mlx` and `rustymimi` on Apple Silicon. "
                "Install with: pip install moshi-mlx rustymimi huggingface-hub sentencepiece"
            ) from exc

        try:
            import mlx.core  # noqa: F401
            import sentencepiece  # noqa: F401
            from huggingface_hub import hf_hub_download  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "KyutaiSTTASR requires `mlx`, `huggingface-hub`, and `sentencepiece`."
            ) from exc

        await asyncio.to_thread(self._load_sync)
        self._started = True
        self._pcm_24k_buf = np.empty(0, dtype=np.float32)
        self._pieces.clear()
        self._audio_cursor_ms = 0.0

    def _extract_eou_prob(self, extra_heads: Any) -> float:
        if extra_heads is None:
            return 0.0
        heads_list = extra_heads if isinstance(extra_heads, (list, tuple)) else [extra_heads]
        if not heads_list:
            return 0.0
        first = heads_list[0]
        arr = np.asarray(first, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return 0.0
        if arr.size == 1:
            val = float(arr[0])
            return val if 0.0 <= val <= 1.0 else float(1.0 / (1.0 + math.exp(-val)))
        exps = np.exp(arr - np.max(arr))
        probs = exps / np.sum(exps)
        return float(probs[-1])

    def _step_mimi_frame_sync(self, frame_24k: np.ndarray) -> tuple[str, bool]:
        assert self._mx is not None
        assert self._mimi is not None
        assert self._gen is not None
        codes = self._mimi.encode_step(frame_24k[None, None, :])
        codes_mx = self._mx.array(codes).transpose(0, 2, 1)[:, :, :8]
        out = self._gen.step_with_extra_heads(other_audio_tokens=codes_mx)
        if isinstance(out, tuple) and len(out) >= 2:
            text_tok, extra_heads = out[0], out[1]
        else:
            text_tok, extra_heads = out, None

        tok_id = int(np.asarray(text_tok).reshape(-1)[0])
        piece = ""
        if tok_id not in (self._pad_token_id, self._ep_token_id, -1):
            raw_piece = self._text_tokenizer.id_to_piece(tok_id)
            piece = raw_piece.replace("▁", " ")
        eou = self._extract_eou_prob(extra_heads) >= self.eou_vad_threshold
        return piece, eou

    async def feed_audio(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[TranscriptEvent]:
        if not self._started:
            raise RuntimeError("KyutaiSTTASR is not started; call start() first")
        arr = _to_mono_float32(samples)
        if arr.size == 0:
            return []
        frames = self._push_mimi_frames(arr, int(sample_rate))
        events: list[TranscriptEvent] = []
        for frame in frames:
            t0 = time.perf_counter()
            piece, eou = await asyncio.to_thread(self._step_mimi_frame_sync, frame)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self._audio_cursor_ms += (float(frame.size) / float(self.MIMI_SAMPLE_RATE)) * 1000.0
            if piece:
                self._pieces.append(piece)
            text = "".join(self._pieces).strip()
            if eou and text:
                events.append(
                    TranscriptEvent(
                        text=text,
                        is_final=True,
                        stable_prefix=text,
                        draft_suffix="",
                        stability_score=1.0,
                        audio_cursor_ms=self._audio_cursor_ms,
                        latency_ms=latency_ms,
                    )
                )
                self._pieces.clear()
            elif piece and text:
                events.append(
                    TranscriptEvent(
                        text=text,
                        is_final=False,
                        stable_prefix=text,
                        draft_suffix="",
                        stability_score=0.9,
                        audio_cursor_ms=self._audio_cursor_ms,
                        latency_ms=latency_ms,
                    )
                )
        return events

    async def flush(self) -> TranscriptEvent | None:
        if not self._started:
            return None
        if self._pcm_24k_buf.size > 0:
            pad_len = self.MIMI_FRAME_SAMPLES - int(self._pcm_24k_buf.size)
            padded = np.pad(self._pcm_24k_buf, (0, max(0, pad_len)))[: self.MIMI_FRAME_SAMPLES]
            self._pcm_24k_buf = np.empty(0, dtype=np.float32)
            piece, _ = await asyncio.to_thread(self._step_mimi_frame_sync, padded)
            if piece:
                self._pieces.append(piece)
        text = "".join(self._pieces).strip()
        self._pieces.clear()
        if not text:
            return None
        return TranscriptEvent(
            text=text,
            is_final=True,
            stable_prefix=text,
            draft_suffix="",
            stability_score=1.0,
            audio_cursor_ms=self._audio_cursor_ms,
            latency_ms=0.0,
        )

    async def reset(self) -> None:
        self._pcm_24k_buf = np.empty(0, dtype=np.float32)
        self._pieces.clear()
        self._audio_cursor_ms = 0.0
        if self._mimi is not None and hasattr(self._mimi, "reset"):
            self._mimi.reset()
        if self._gen is not None and hasattr(self._gen, "reset"):
            self._gen.reset()

    async def close(self) -> None:
        self._started = False
        self._pcm_24k_buf = np.empty(0, dtype=np.float32)
        self._pieces.clear()
        self._mimi = None
        self._gen = None
        self._text_tokenizer = None
        self._mx = None


class MoonshineStreamingASR:
    """On-device streaming ASR adapter wrapping ``moonshine_voice``."""

    DEFAULT_MODEL_ID = "moonshine/base"

    def __init__(
        self,
        model_id: str | None = None,
        *,
        sample_rate: int = 16000,
    ) -> None:
        self.model_id = model_id or self.DEFAULT_MODEL_ID
        self.sample_rate = int(sample_rate)
        self._transcriber: Any = None
        self._stream: Any = None
        self._started = False
        self._audio_cursor_ms = 0.0
        self._last_partial = ""
        self._pending_events: list[TranscriptEvent] = []

    def _init_sync(self) -> None:
        import moonshine_voice

        model_path = Path(self.model_id)
        if model_path.exists():
            self._transcriber = moonshine_voice.Transcriber(model_path=str(model_path))
        elif hasattr(moonshine_voice, "get_model_for_language"):
            path, arch = moonshine_voice.get_model_for_language("en")
            self._transcriber = moonshine_voice.Transcriber(model_path=path, model_arch=arch)
        else:
            self._transcriber = moonshine_voice.Transcriber()

        self._stream = self._transcriber.create_stream()
        if hasattr(self._stream, "add_listener"):
            self._stream.add_listener(self._on_moonshine_event)
        if hasattr(self._stream, "start"):
            self._stream.start()

    def _on_moonshine_event(self, event: Any) -> None:
        line = getattr(event, "line", None)
        text = str(getattr(line, "text", "") or getattr(event, "text", "")).strip()
        if not text:
            return
        event_name = type(event).__name__.lower()
        is_final = bool(getattr(line, "is_complete", False)) or "completed" in event_name
        self._pending_events.append(
            TranscriptEvent(
                text=text,
                is_final=is_final,
                stable_prefix=text if is_final else "",
                draft_suffix="" if is_final else text,
                stability_score=1.0 if is_final else 0.5,
                audio_cursor_ms=self._audio_cursor_ms,
                latency_ms=0.0,
            )
        )

    async def start(self) -> None:
        try:
            import moonshine_voice  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "MoonshineStreamingASR requires `moonshine-voice`. "
                "Install with: pip install moonshine-voice"
            ) from exc

        await asyncio.to_thread(self._init_sync)
        self._started = True
        self._audio_cursor_ms = 0.0
        self._last_partial = ""
        self._pending_events.clear()

    def _feed_sync(self, samples: np.ndarray, sample_rate: int) -> list[TranscriptEvent]:
        assert self._stream is not None
        self._stream.add_audio(samples.tolist(), sample_rate)
        if hasattr(self._stream, "update_transcription"):
            transcript = self._stream.update_transcription(0)
            if not self._pending_events and transcript is not None:
                lines = getattr(transcript, "lines", None) or []
                if lines:
                    text = " ".join(
                        str(getattr(line, "text", "")).strip() for line in lines
                    ).strip()
                    if text and text != self._last_partial:
                        self._last_partial = text
                        is_complete = bool(getattr(lines[-1], "is_complete", False))
                        self._pending_events.append(
                            TranscriptEvent(
                                text=text,
                                is_final=is_complete,
                                stable_prefix=text if is_complete else "",
                                draft_suffix="" if is_complete else text,
                                stability_score=1.0 if is_complete else 0.6,
                                audio_cursor_ms=self._audio_cursor_ms,
                                latency_ms=0.0,
                            )
                        )
        out = list(self._pending_events)
        self._pending_events.clear()
        return out

    async def feed_audio(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[TranscriptEvent]:
        if not self._started or self._stream is None:
            raise RuntimeError("MoonshineStreamingASR is not started; call start() first")
        arr = _to_mono_float32(samples)
        if arr.size == 0:
            return []
        chunk = _resample_audio(arr, int(sample_rate), self.sample_rate)
        t0 = time.perf_counter()
        self._audio_cursor_ms += (float(chunk.size) / float(self.sample_rate)) * 1000.0
        events = await asyncio.to_thread(self._feed_sync, chunk, self.sample_rate)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        for ev in events:
            ev.audio_cursor_ms = self._audio_cursor_ms
            ev.latency_ms = elapsed_ms
            self._last_partial = "" if ev.is_final else ev.text
        return events

    async def flush(self) -> TranscriptEvent | None:
        if not self._started or self._stream is None:
            return None
        if hasattr(self._stream, "stop"):
            await asyncio.to_thread(self._stream.stop)
        if self._pending_events:
            last = self._pending_events[-1]
            self._pending_events.clear()
            last.is_final = True
            last.stable_prefix = last.text
            last.draft_suffix = ""
            last.stability_score = 1.0
            self._last_partial = ""
            return last
        if self._last_partial:
            text = self._last_partial
            self._last_partial = ""
            return TranscriptEvent(
                text=text,
                is_final=True,
                stable_prefix=text,
                draft_suffix="",
                stability_score=1.0,
                audio_cursor_ms=self._audio_cursor_ms,
                latency_ms=0.0,
            )
        return None

    async def reset(self) -> None:
        self._audio_cursor_ms = 0.0
        self._last_partial = ""
        self._pending_events.clear()
        if self._started and self._transcriber is not None:
            if self._stream is not None and hasattr(self._stream, "stop"):
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self._stream.stop)
            self._stream = self._transcriber.create_stream()
            if hasattr(self._stream, "add_listener"):
                self._stream.add_listener(self._on_moonshine_event)
            if hasattr(self._stream, "start"):
                await asyncio.to_thread(self._stream.start)

    async def close(self) -> None:
        self._started = False
        if self._stream is not None and hasattr(self._stream, "stop"):
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self._stream.stop)
        if self._transcriber is not None and hasattr(self._transcriber, "close"):
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self._transcriber.close)
        self._stream = None
        self._transcriber = None


class MLXWhisperASR:
    """Sliding-window VAD-gated streaming adapter over ``mlx_whisper``."""

    DEFAULT_MODEL_ID = "mlx-community/whisper-large-v3-turbo"

    def __init__(
        self,
        model_id: str | None = None,
        *,
        sample_rate: int = 16000,
        eou_silence_ms: int = 220,
        step_ms: int = 240,
        max_window_s: float = 12.0,
        language: str | None = "en",
    ) -> None:
        self.model_id = model_id or self.DEFAULT_MODEL_ID
        self.sample_rate = int(sample_rate)
        self.eou_silence_ms = int(eou_silence_ms)
        self.step_ms = int(step_ms)
        self.max_window_s = float(max_window_s)
        self.language = language

        self._mlx_whisper: Any = None
        self._vad = EnergyVAD(sample_rate=self.sample_rate, eou_silence_ms=self.eou_silence_ms)
        self._utterance_chunks: list[np.ndarray] = []
        self._pending_step_ms = 0.0
        self._audio_cursor_ms = 0.0
        self._last_text = ""
        self._started = False

    async def start(self) -> None:
        try:
            import mlx_whisper
        except ImportError as exc:
            raise ImportError(
                "MLXWhisperASR requires `mlx-whisper` on Apple Silicon. "
                "Install with: pip install mlx-whisper"
            ) from exc
        self._mlx_whisper = mlx_whisper
        self._vad.reset()
        self._utterance_chunks.clear()
        self._pending_step_ms = 0.0
        self._audio_cursor_ms = 0.0
        self._last_text = ""
        self._started = True

    def _transcribe_sync(self, audio: np.ndarray) -> str:
        assert self._mlx_whisper is not None
        kwargs: dict[str, Any] = {"path_or_hf_repo": self.model_id}
        if self.language:
            kwargs["language"] = self.language
        result = self._mlx_whisper.transcribe(audio, **kwargs)
        if isinstance(result, dict):
            return str(result.get("text", "")).strip()
        return str(getattr(result, "text", "")).strip()

    async def feed_audio(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[TranscriptEvent]:
        if not self._started or self._mlx_whisper is None:
            raise RuntimeError("MLXWhisperASR is not started; call start() first")
        arr = _to_mono_float32(samples)
        if arr.size == 0:
            return []
        chunk = _resample_audio(arr, int(sample_rate), self.sample_rate)
        dur_ms = (float(chunk.size) / float(self.sample_rate)) * 1000.0
        self._audio_cursor_ms += dur_ms

        vad_state = self._vad.process(chunk)
        if vad_state.is_speech or vad_state.speech_started:
            self._utterance_chunks.append(chunk)
            max_samples = int(self.max_window_s * self.sample_rate)
            total = sum(int(c.size) for c in self._utterance_chunks)
            while total > max_samples and len(self._utterance_chunks) > 1:
                removed = self._utterance_chunks.pop(0)
                total -= int(removed.size)
            if vad_state.is_speech:
                self._pending_step_ms += dur_ms

        if vad_state.end_of_utterance and self._utterance_chunks:
            audio = np.concatenate(self._utterance_chunks)
            self._utterance_chunks.clear()
            self._pending_step_ms = 0.0
            t0 = time.perf_counter()
            text = await asyncio.to_thread(self._transcribe_sync, audio)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self._last_text = ""
            if not text:
                return []
            return [
                TranscriptEvent(
                    text=text,
                    is_final=True,
                    stable_prefix=text,
                    draft_suffix="",
                    stability_score=1.0,
                    audio_cursor_ms=self._audio_cursor_ms,
                    latency_ms=latency_ms,
                )
            ]

        if (
            vad_state.is_speech
            and vad_state.speech_started
            and self._utterance_chunks
            and self._pending_step_ms >= float(self.step_ms)
        ):
            self._pending_step_ms = 0.0
            audio = np.concatenate(self._utterance_chunks)
            t0 = time.perf_counter()
            text = await asyncio.to_thread(self._transcribe_sync, audio)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if text:
                self._last_text = text
                return [
                    TranscriptEvent(
                        text=text,
                        is_final=False,
                        stable_prefix="",
                        draft_suffix=text,
                        stability_score=0.5,
                        audio_cursor_ms=self._audio_cursor_ms,
                        latency_ms=latency_ms,
                    )
                ]
        return []

    async def flush(self) -> TranscriptEvent | None:
        if not self._started or not self._utterance_chunks:
            return None
        audio = np.concatenate(self._utterance_chunks)
        self._utterance_chunks.clear()
        self._pending_step_ms = 0.0
        self._vad.reset()
        t0 = time.perf_counter()
        text = await asyncio.to_thread(self._transcribe_sync, audio)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._last_text = ""
        if not text:
            return None
        return TranscriptEvent(
            text=text,
            is_final=True,
            stable_prefix=text,
            draft_suffix="",
            stability_score=1.0,
            audio_cursor_ms=self._audio_cursor_ms,
            latency_ms=latency_ms,
        )

    async def reset(self) -> None:
        self._vad.reset()
        self._utterance_chunks.clear()
        self._pending_step_ms = 0.0
        self._audio_cursor_ms = 0.0
        self._last_text = ""

    async def close(self) -> None:
        self._started = False
        self._utterance_chunks.clear()
        self._mlx_whisper = None


class RealtimeWebSocketASR:
    """Streaming WebSocket ASR adapter supporting Deepgram Live and OpenAI Realtime."""

    def __init__(
        self,
        provider: Literal["deepgram", "openai-realtime"] = "deepgram",
        *,
        model_id: str | None = None,
        sample_rate: int = 16000,
        api_key: str | None = None,
        api_key_env: str | None = None,
        url: str | None = None,
    ) -> None:
        self.provider = provider
        if provider == "deepgram":
            self.model_id = model_id or "nova-3"
            self.api_key_env = api_key_env or "DEEPGRAM_API_KEY"
            self.url = url or (
                f"wss://api.deepgram.com/v1/listen?model={self.model_id}"
                f"&encoding=linear16&sample_rate={int(sample_rate)}&channels=1"
                f"&interim_results=true&endpointing=220"
            )
        elif provider == "openai-realtime":
            self.model_id = model_id or "gpt-4o-transcribe"
            self.api_key_env = api_key_env or "OPENAI_API_KEY"
            self.url = url or "wss://api.openai.com/v1/realtime?intent=transcription"
        else:
            raise ValueError(f"Unsupported WebSocket ASR provider: {provider!r}")

        self.sample_rate = int(sample_rate)
        self.api_key = api_key
        self._ws: Any = None
        self._recv_task: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[TranscriptEvent] = asyncio.Queue()
        self._audio_cursor_ms = 0.0
        self._started = False

    def _parse_server_message(self, raw_message: str | bytes) -> TranscriptEvent | None:
        if isinstance(raw_message, bytes):
            raw_message = raw_message.decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw_message)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None

        if self.provider == "deepgram":
            channel = payload.get("channel")
            if not isinstance(channel, dict):
                return None
            alternatives = channel.get("alternatives") or []
            if not alternatives:
                return None
            transcript = str(alternatives[0].get("transcript", "")).strip()
            if not transcript:
                return None
            is_final = bool(payload.get("is_final", False) or payload.get("speech_final", False))
            conf = float(alternatives[0].get("confidence", 0.0) or 0.0)
            return TranscriptEvent(
                text=transcript,
                is_final=is_final,
                stable_prefix=transcript if is_final else "",
                draft_suffix="" if is_final else transcript,
                stability_score=1.0 if is_final else conf,
                audio_cursor_ms=self._audio_cursor_ms,
                latency_ms=0.0,
            )

        msg_type = str(payload.get("type", ""))
        if msg_type == "conversation.item.input_audio_transcription.delta":
            delta = str(payload.get("delta", "")).strip()
            if not delta:
                return None
            return TranscriptEvent(
                text=delta,
                is_final=False,
                draft_suffix=delta,
                stability_score=0.5,
                audio_cursor_ms=self._audio_cursor_ms,
                latency_ms=0.0,
            )
        if msg_type == "conversation.item.input_audio_transcription.completed":
            transcript = str(payload.get("transcript", "")).strip()
            if not transcript:
                return None
            return TranscriptEvent(
                text=transcript,
                is_final=True,
                stable_prefix=transcript,
                draft_suffix="",
                stability_score=1.0,
                audio_cursor_ms=self._audio_cursor_ms,
                latency_ms=0.0,
            )
        return None

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        try:
            async for message in self._ws:
                event = self._parse_server_message(message)
                if event is not None:
                    await self._queue.put(event)
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def start(self) -> None:
        try:
            import websockets
        except ImportError as exc:
            raise ImportError(
                "RealtimeWebSocketASR requires `websockets`. "
                "Install with: pip install 'clickround[voice]'"
            ) from exc

        token = self.api_key or os.environ.get(self.api_key_env)
        if not token:
            raise RuntimeError(
                f"Missing API key for {self.provider}: set `{self.api_key_env}` or pass `api_key`"
            )

        if self.provider == "deepgram":
            headers = {"Authorization": f"Token {token}"}
        else:
            headers = {
                "Authorization": f"Bearer {token}",
                "OpenAI-Beta": "realtime=v1",
            }

        self._ws = await websockets.connect(self.url, additional_headers=headers)
        if self.provider == "openai-realtime":
            await self._ws.send(
                json.dumps(
                    {
                        "type": "transcription_session.update",
                        "session": {
                            "input_audio_format": "pcm16",
                            "input_audio_transcription": {"model": self.model_id},
                            "turn_detection": {"type": "server_vad", "silence_duration_ms": 220},
                        },
                    }
                )
            )
        self._recv_task = asyncio.create_task(self._recv_loop())
        self._started = True
        self._audio_cursor_ms = 0.0

    def _drain_events(self) -> list[TranscriptEvent]:
        events: list[TranscriptEvent] = []
        while not self._queue.empty():
            events.append(self._queue.get_nowait())
        return events

    async def feed_audio(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[TranscriptEvent]:
        if not self._started or self._ws is None:
            raise RuntimeError("RealtimeWebSocketASR is not started; call start() first")
        arr = _to_mono_float32(samples)
        if arr.size > 0:
            chunk = _resample_audio(arr, int(sample_rate), self.sample_rate)
            self._audio_cursor_ms += (float(chunk.size) / float(self.sample_rate)) * 1000.0
            pcm16 = _float32_to_pcm16_bytes(chunk)
            if self.provider == "deepgram":
                await self._ws.send(pcm16)
            else:
                encoded = base64.b64encode(pcm16).decode("ascii")
                await self._ws.send(
                    json.dumps({"type": "input_audio_buffer.append", "audio": encoded})
                )
        return self._drain_events()

    async def flush(self) -> TranscriptEvent | None:
        if not self._started or self._ws is None:
            return None
        if self.provider == "deepgram":
            await self._ws.send(json.dumps({"type": "Finalize"}))
        else:
            await self._ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        await asyncio.sleep(0.05)
        events = self._drain_events()
        if not events:
            return None
        final_events = [ev for ev in events if ev.is_final]
        return final_events[-1] if final_events else replace(events[-1], is_final=True)

    async def reset(self) -> None:
        self._audio_cursor_ms = 0.0
        self._drain_events()

    async def close(self) -> None:
        self._started = False
        if self._recv_task is not None:
            self._recv_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._recv_task
            self._recv_task = None
        if self._ws is not None:
            with contextlib.suppress(Exception):
                if self.provider == "deepgram":
                    await self._ws.send(json.dumps({"type": "CloseStream"}))
                await self._ws.close()
            self._ws = None


class MockStreamingASR:
    """Deterministic scripted partial/final ASR for offline tests and benchmarks."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        eou_silence_ms: int = 220,
        script: Sequence[tuple[int, TranscriptEvent]] | None = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.eou_silence_ms = int(eou_silence_ms)
        self._vad = EnergyVAD(sample_rate=self.sample_rate, eou_silence_ms=self.eou_silence_ms)
        self._script: list[tuple[int, TranscriptEvent]] = []
        self._emitted_indices: set[int] = set()
        self._chunk_count = 0
        self._audio_cursor_ms = 0.0
        self._last_event: TranscriptEvent | None = None
        self._finalized = False
        self._started = False
        if script is not None:
            self.feed_script(script)

    def feed_script(self, events: Sequence[tuple[int, TranscriptEvent]]) -> None:
        """Register ``(chunk_threshold, TranscriptEvent)`` pairs emitted deterministically."""
        self._script = sorted(
            ((int(threshold), ev) for threshold, ev in events),
            key=lambda item: item[0],
        )
        self._emitted_indices.clear()
        self._chunk_count = 0
        self._audio_cursor_ms = 0.0
        self._last_event = None
        self._finalized = False
        self._vad.reset()

    async def start(self) -> None:
        self._started = True
        self._chunk_count = 0
        self._emitted_indices.clear()
        self._audio_cursor_ms = 0.0
        self._last_event = None
        self._finalized = False
        self._vad.reset()

    def _next_deferred_final(self) -> TranscriptEvent | None:
        for idx, (threshold, ev) in enumerate(self._script):
            if idx in self._emitted_indices:
                continue
            if threshold < 0 or ev.is_final:
                self._emitted_indices.add(idx)
                return ev
        return None

    async def feed_audio(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[TranscriptEvent]:
        arr = _to_mono_float32(samples)
        sr = int(sample_rate) if sample_rate > 0 else self.sample_rate
        self._chunk_count += 1
        if arr.size > 0:
            self._audio_cursor_ms += (float(arr.size) / float(sr)) * 1000.0

        emitted: list[TranscriptEvent] = []
        for idx, (threshold, ev) in enumerate(self._script):
            if idx in self._emitted_indices:
                continue
            if 0 <= threshold <= self._chunk_count:
                self._emitted_indices.add(idx)
                emitted.append(ev)
                self._last_event = ev
                self._finalized = ev.is_final

        if arr.size > 0:
            chunk = _resample_audio(arr, sr, self.sample_rate) if sr != self.sample_rate else arr
            vad_state = self._vad.process(chunk)
            if vad_state.end_of_utterance and not self._finalized:
                deferred = self._next_deferred_final()
                if deferred is not None:
                    emitted.append(deferred)
                    self._last_event = deferred
                    self._finalized = True
                elif self._last_event is not None and self._last_event.text.strip():
                    final_ev = TranscriptEvent(
                        text=self._last_event.text,
                        is_final=True,
                        stable_prefix=self._last_event.text,
                        draft_suffix="",
                        stability_score=1.0,
                        audio_cursor_ms=self._audio_cursor_ms,
                        latency_ms=0.0,
                    )
                    emitted.append(final_ev)
                    self._last_event = final_ev
                    self._finalized = True

        return emitted

    async def flush(self) -> TranscriptEvent | None:
        if self._finalized:
            return None
        deferred = self._next_deferred_final()
        if deferred is not None:
            self._last_event = deferred
            self._finalized = True
            return deferred
        if self._last_event is not None and self._last_event.text.strip():
            final_ev = TranscriptEvent(
                text=self._last_event.text,
                is_final=True,
                stable_prefix=self._last_event.text,
                draft_suffix="",
                stability_score=1.0,
                audio_cursor_ms=self._audio_cursor_ms,
                latency_ms=0.0,
            )
            self._last_event = final_ev
            self._finalized = True
            return final_ev
        return None

    async def reset(self) -> None:
        self._chunk_count = 0
        self._emitted_indices.clear()
        self._audio_cursor_ms = 0.0
        self._last_event = None
        self._finalized = False
        self._vad.reset()

    async def close(self) -> None:
        self._started = False


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def create_streaming_asr(config: VoiceConfig | None = None) -> StreamingASR:
    """Instantiate a ``StreamingASR`` backend matching ``VoiceConfig.asr_backend``."""
    cfg = config or VoiceConfig()
    backend = cfg.asr_backend
    if backend == "auto":
        if _module_available("parakeet_mlx"):
            backend = "parakeet-mlx"
        elif _module_available("moshi_mlx") and _module_available("rustymimi"):
            backend = "kyutai-stt"
        elif _module_available("moonshine_voice"):
            backend = "moonshine"
        elif _module_available("mlx_whisper"):
            backend = "mlx-whisper"
        else:
            backend = "parakeet-mlx"

    if backend == "parakeet-mlx":
        return ParakeetMLXASR(model_id=cfg.model_id, sample_rate=cfg.sample_rate)
    if backend == "kyutai-stt":
        return KyutaiSTTASR(model_id=cfg.model_id, sample_rate=cfg.sample_rate)
    if backend == "moonshine":
        return MoonshineStreamingASR(model_id=cfg.model_id, sample_rate=cfg.sample_rate)
    if backend == "mlx-whisper":
        return MLXWhisperASR(
            model_id=cfg.model_id,
            sample_rate=cfg.sample_rate,
            eou_silence_ms=cfg.eou_silence_ms,
        )
    if backend in ("deepgram", "openai-realtime"):
        return RealtimeWebSocketASR(
            provider=backend,
            model_id=cfg.model_id,
            sample_rate=cfg.sample_rate,
        )
    if backend == "mock":
        return MockStreamingASR(
            sample_rate=cfg.sample_rate,
            eou_silence_ms=cfg.eou_silence_ms,
        )
    raise ValueError(f"Unsupported ASR backend: {cfg.asr_backend!r}")


__all__ = [
    "KyutaiSTTASR",
    "MLXWhisperASR",
    "MockStreamingASR",
    "MoonshineStreamingASR",
    "ParakeetMLXASR",
    "RealtimeWebSocketASR",
    "StreamingASR",
    "TranscriptEvent",
    "create_streaming_asr",
]
