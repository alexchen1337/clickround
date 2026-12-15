"""Tests for AudioRingBuffer, EnergyVAD, streaming ASR adapters, and SpeculativeVoiceController."""

from __future__ import annotations

import asyncio
import builtins
import importlib.util
import json
import sys
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from clickround.actions.schema import ClickAction, DoubleClickAction, ScrollAction
from clickround.audio import (
    AudioRingBuffer,
    EnergyVAD,
    KyutaiSTTASR,
    MLXWhisperASR,
    MockStreamingASR,
    MoonshineStreamingASR,
    ParakeetMLXASR,
    RealtimeWebSocketASR,
    SpeculativeVoiceController,
    StreamingASR,
    TranscriptEvent,
    create_streaming_asr,
)
from clickround.bridge.simulated import SimulatedDesktopBridge
from clickround.config import GroundingConfig, VoiceConfig
from clickround.grounding.engine import SpeculativeGroundingEngine
from clickround.grounding.types import FrameSnapshot, GroundingResult, StageTimings


class SpyGroundingBackend:
    """Tiny deterministic ``GroundingBackend`` matching ``SimulatedDesktopBridge`` widget layout."""

    def __init__(self, bridge: SimulatedDesktopBridge) -> None:
        self._bridge = bridge
        self._loaded = False
        self.encode_calls: list[int] = []
        self.ground_calls: list[str] = []

    @property
    def model_id(self) -> str:
        return "mock/spy-seg2click"

    @property
    def pixel_shuffle_factor(self) -> int:
        return 32

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def encode_image_and_prefill_prefix(
        self,
        image: Image.Image,
        frame_hash: int,
    ) -> FrameSnapshot:
        self.encode_calls.append(int(frame_hash))
        snap = FrameSnapshot(
            frame_hash=int(frame_hash),
            grid_thw=(1, 16, 16),
            grid_hw=(8, 8),
            processed_hw=(256, 256),
            image_size=image.size,
        )
        snap._timings_ms = (1.5, 2.0)  # type: ignore[attr-defined]
        return snap

    def _result_for_instruction(self, instruction: str, *, cache_hit: bool) -> GroundingResult:
        center = self._bridge.get_widget_center(instruction)
        if center is None:
            cx, cy = 0.5, 0.5
            bbox = (0.45, 0.45, 0.55, 0.55)
        else:
            cx, cy = center
            bbox = (max(0.0, cx - 0.075), max(0.0, cy - 0.035), min(1.0, cx + 0.075), min(1.0, cy + 0.035))
        return GroundingResult(
            x=float(cx),
            y=float(cy),
            confidence=0.95,
            bbox=bbox,
            decode_reason="component_centroid",
            area_ratio=0.015,
            ambiguity=0.0,
            grid_hw=(8, 8),
            pixel_shuffle_factor=32,
            timings_ms=StageTimings(
                vision_ms=0.0 if cache_hit else 1.5,
                prefix_prefill_ms=0.0 if cache_hit else 2.0,
                suffix_prefill_ms=0.4,
                decoder_ms=0.8,
                postprocess_ms=0.2,
                total_ms=1.4 if cache_hit else 4.9,
                cache_hit=cache_hit,
            ),
        )

    def ground_with_snapshot(
        self,
        snapshot: FrameSnapshot,
        instruction: str,
        *,
        threshold: float = 0.5,
    ) -> GroundingResult:
        del snapshot, threshold
        self.ground_calls.append(instruction)
        return self._result_for_instruction(instruction, cache_hit=True)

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
        del image, threshold
        self.ground_calls.append(instruction)
        return self._result_for_instruction(instruction, cache_hit=False)


def _tone(freq_hz: float, num_samples: int, amp: float = 0.15, sr: int = 16000) -> np.ndarray:
    t = np.arange(num_samples, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_audio_ring_buffer_wraparound_and_slicing() -> None:
    buf = AudioRingBuffer(capacity_samples=100)
    assert buf.cursor == 0
    assert len(buf) == 0

    first = np.arange(60, dtype=np.float32)
    assert buf.push(first) == 60
    assert buf.cursor == 60
    assert len(buf) == 60
    assert np.array_equal(buf.read_last(10), np.arange(50, 60, dtype=np.float32))

    second = np.arange(60, 130, dtype=np.float32)
    assert buf.push(second) == 130
    assert buf.cursor == 130
    assert buf.oldest_cursor == 30
    assert len(buf) == 100

    assert np.array_equal(buf.read_last(100), np.arange(30, 130, dtype=np.float32))
    assert np.array_equal(buf.read_slice(85, 115), np.arange(85, 115, dtype=np.float32))
    assert np.array_equal(buf.read_slice(10, 45), np.arange(30, 45, dtype=np.float32))
    assert buf.read_slice(0, 30).size == 0

    oversized = np.arange(1000, 1250, dtype=np.float32)
    assert buf.push(oversized) == 380
    assert np.array_equal(buf.read_last(100), np.arange(1150, 1250, dtype=np.float32))

    buf.clear()
    assert buf.cursor == 0
    assert len(buf) == 0
    assert buf.read_last(10).size == 0


def test_energy_vad_hangover_eou_and_low_band_rejection() -> None:
    vad = EnergyVAD(
        sample_rate=16000,
        frame_ms=20,
        eou_silence_ms=220,
        min_speech_ms=80,
        threshold_ratio=2.6,
    )
    silence = np.zeros(320, dtype=np.float32)
    speech = _tone(440.0, 320, amp=0.12)
    hum_60hz = _tone(60.0, 320, amp=0.12)

    for _ in range(5):
        st = vad.process(silence)
        assert not st.is_speech
        assert not st.speech_started
        assert not st.end_of_utterance

    # 60Hz hum must be rejected by high-band energy check.
    for _ in range(6):
        st = vad.process(hum_60hz)
        assert not st.is_speech
        assert not st.speech_started

    # 40ms transient spike (< 80ms min_speech_ms) should not latch speech_started.
    for _ in range(2):
        st = vad.process(speech)
        assert st.is_speech
        assert not st.speech_started
    assert not vad.process(silence).speech_started

    # Sustained speech >= 80ms sets speech_started=True.
    for idx in range(5):
        st = vad.process(speech)
        assert st.is_speech
        if idx >= 3:
            assert st.speech_started
        assert not st.end_of_utterance

    # 10 frames = 200ms silence (< 220ms): hangover keeps EOU False.
    for frame_idx in range(1, 11):
        st = vad.process(silence)
        assert not st.is_speech
        assert st.speech_started
        assert not st.end_of_utterance
        assert st.silence_duration_ms == pytest.approx(frame_idx * 20.0)

    # 11th frame = 220ms silence triggers EOU exactly once.
    eou_state = vad.process(silence)
    assert not eou_state.is_speech
    assert eou_state.end_of_utterance
    assert eou_state.silence_duration_ms == pytest.approx(220.0)
    assert eou_state.speech_duration_ms >= 80.0

    # Next silence frame is idle again.
    post_state = vad.process(silence)
    assert not post_state.speech_started
    assert not post_state.end_of_utterance


def test_mock_asr_thresholds_and_silence_flush() -> None:
    async def _run() -> None:
        asr = MockStreamingASR(sample_rate=16000, eou_silence_ms=220)
        await asr.start()
        asr.feed_script(
            [
                (1, TranscriptEvent("click", is_final=False)),
                (2, TranscriptEvent("click Submit", is_final=False)),
            ]
        )
        speech = _tone(440.0, 320, amp=0.12)
        silence = np.zeros(320, dtype=np.float32)

        assert [e.text for e in await asr.feed_audio(speech)] == ["click"]
        assert [e.text for e in await asr.feed_audio(speech)] == ["click Submit"]
        assert await asr.feed_audio(speech) == []
        assert await asr.feed_audio(speech) == []

        eou_events: list[TranscriptEvent] = []
        for _ in range(11):
            eou_events.extend(await asr.feed_audio(silence))
        assert len(eou_events) == 1
        assert eou_events[0].is_final is True
        assert eou_events[0].text == "click Submit"

        # Verify flush() finalizes buffered partial when no silence EOU occurred.
        await asr.reset()
        asr.feed_script([(1, TranscriptEvent("open Notes", is_final=False))])
        await asr.feed_audio(silence)
        flushed = await asr.flush()
        assert flushed is not None
        assert flushed.is_final is True
        assert flushed.text == "open Notes"
        assert await asr.flush() is None

    asyncio.run(_run())


def test_speculative_voice_preground_and_zero_wait_commit() -> None:
    async def _run() -> None:
        bridge = SimulatedDesktopBridge()
        await bridge.connect()
        await bridge.start_stream()
        frame = await bridge.latest_frame()
        assert frame is not None

        backend = SpyGroundingBackend(bridge)
        engine = SpeculativeGroundingEngine(backend, GroundingConfig(backend="mock"))
        await engine.awarm_up()
        await engine.asubmit_frame(frame.image, frame.frame_hash)

        cfg = VoiceConfig(
            asr_backend="mock",
            speculative_stability_chunks=2,
            speculative_min_words=2,
        )
        controller = SpeculativeVoiceController(engine, bridge, config=cfg)
        asr = MockStreamingASR()
        await asr.start()
        asr.feed_script(
            [
                (1, TranscriptEvent("click", is_final=False)),
                (2, TranscriptEvent("click Submit", is_final=False)),
                (3, TranscriptEvent("click Submit", is_final=False)),
                (4, TranscriptEvent("click Submit", is_final=True)),
            ]
        )

        chunk = np.zeros(320, dtype=np.float32)

        d1 = await controller.on_transcript_event((await asr.feed_audio(chunk))[0])
        assert d1.kind == "none"
        assert backend.ground_calls == []
        assert bridge.overlay is None

        d2 = await controller.on_transcript_event((await asr.feed_audio(chunk))[0])
        assert d2.kind == "none"
        assert backend.ground_calls == []

        d3 = await controller.on_transcript_event((await asr.feed_audio(chunk))[0])
        assert d3.kind == "speculative_ready"
        assert backend.ground_calls == ["Submit"]
        assert d3.grounding is not None
        submit_center = bridge.get_widget_center("Submit")
        assert submit_center is not None
        assert bridge.overlay is not None
        assert bridge.overlay.active is True
        assert bridge.overlay.click_point == pytest.approx(submit_center)

        d4 = await controller.on_transcript_event((await asr.feed_audio(chunk))[0])
        assert d4.kind == "commit"
        assert d4.post_eou_ms < 5.0
        assert isinstance(d4.action, ClickAction)
        assert d4.action.target == "Submit"
        assert d4.grounding is d3.grounding
        assert backend.ground_calls == ["Submit"]

        await bridge.close()

    asyncio.run(_run())


def test_speculative_voice_self_correction_regrounds_target() -> None:
    async def _run() -> None:
        bridge = SimulatedDesktopBridge()
        await bridge.connect()
        await bridge.start_stream()
        frame = await bridge.latest_frame()
        assert frame is not None

        backend = SpyGroundingBackend(bridge)
        engine = SpeculativeGroundingEngine(backend, GroundingConfig(backend="mock"))
        await engine.asubmit_frame(frame.image, frame.frame_hash)

        controller = SpeculativeVoiceController(engine, bridge)
        cancel_center = bridge.get_widget_center("Cancel")
        submit_center = bridge.get_widget_center("Submit")
        assert cancel_center is not None
        assert submit_center is not None

        assert (
            await controller.on_transcript_event(TranscriptEvent("click Cancel", is_final=False))
        ).kind == "none"
        d_cancel = await controller.on_transcript_event(
            TranscriptEvent("click Cancel", is_final=False)
        )
        assert d_cancel.kind == "speculative_ready"
        assert controller.state.speculative_target == "Cancel"
        assert bridge.overlay is not None
        assert bridge.overlay.click_point == pytest.approx(cancel_center)

        # Mid-speech self-correction immediately cancels stale Cancel target.
        d_corr1 = await controller.on_transcript_event(
            TranscriptEvent("click Cancel... no, click Submit", is_final=False)
        )
        assert d_corr1.kind == "none"
        assert controller.state.speculative_target is None
        assert bridge.overlay is not None
        assert bridge.overlay.active is False
        assert bridge.overlay.click_point is None

        # Second stable partial re-grounds Submit.
        d_corr2 = await controller.on_transcript_event(
            TranscriptEvent("click Cancel... no, click Submit", is_final=False)
        )
        assert d_corr2.kind == "reground"
        assert controller.state.speculative_target == "Submit"
        assert backend.ground_calls == ["Cancel", "Submit"]
        assert bridge.overlay.active is True
        assert bridge.overlay.click_point == pytest.approx(submit_center)

        # Final EOU commits Submit with zero-wait speculative hit.
        d_final = await controller.on_transcript_event(
            TranscriptEvent("click Cancel... no, click Submit", is_final=True)
        )
        assert d_final.kind == "commit"
        assert d_final.post_eou_ms < 5.0
        assert isinstance(d_final.action, ClickAction)
        assert d_final.action.target == "Submit"
        assert d_final.grounding is d_corr2.grounding
        assert backend.ground_calls == ["Cancel", "Submit"]

        await bridge.close()

    asyncio.run(_run())


def test_speculative_voice_wait_stop_cancels_and_destructive_not_pregrounded() -> None:
    async def _run() -> None:
        bridge = SimulatedDesktopBridge()
        await bridge.connect()
        await bridge.start_stream()
        frame = await bridge.latest_frame()
        assert frame is not None

        backend = SpyGroundingBackend(bridge)
        engine = SpeculativeGroundingEngine(backend, GroundingConfig(backend="mock"))
        await engine.asubmit_frame(frame.image, frame.frame_hash)

        controller = SpeculativeVoiceController(engine, bridge)

        # Pre-ground non-destructive target first.
        await controller.on_transcript_event(TranscriptEvent("click Search", is_final=False))
        d_ready = await controller.on_transcript_event(
            TranscriptEvent("click Search", is_final=False)
        )
        assert d_ready.kind == "speculative_ready"
        assert bridge.overlay is not None and bridge.overlay.click_point is not None

        # "wait stop" cancels immediately and clears HUD reticle.
        d_stop = await controller.on_transcript_event(
            TranscriptEvent("wait stop", is_final=False)
        )
        assert d_stop.kind == "cancel"
        assert controller.state.cancelled is True
        assert controller.state.speculative_target is None
        assert bridge.overlay.active is False
        assert bridge.overlay.click_point is None

        # Finish utterance and verify destructive targets are NEVER pre-grounded mid-utterance.
        await controller.on_transcript_event(TranscriptEvent("wait stop", is_final=True))
        backend.ground_calls.clear()
        bridge.overlay = None

        for target in ("Delete", "Send"):
            d_p1 = await controller.on_transcript_event(
                TranscriptEvent(f"click {target}", is_final=False)
            )
            d_p2 = await controller.on_transcript_event(
                TranscriptEvent(f"click {target}", is_final=False)
            )
            assert d_p1.kind == "none"
            assert d_p2.kind == "none"
            assert backend.ground_calls == []
            assert bridge.overlay is None
            controller.reset()

        await bridge.close()

    asyncio.run(_run())


def test_kyutai_mimi_resampling_and_websocket_parsing() -> None:
    kyutai = KyutaiSTTASR()
    # 1280 samples @ 16kHz == 80ms == 1920 samples @ 24kHz.
    frames = kyutai._push_mimi_frames(_tone(440.0, 1280), 16000)
    assert len(frames) == 1
    assert frames[0].shape == (1920,)
    assert frames[0].dtype == np.float32

    # Feeding 20ms chunks (320 samples @ 16kHz) emits a 1920-sample Mimi frame on chunk 6.
    kyutai._pcm_24k_buf = np.empty(0, dtype=np.float32)
    collected: list[np.ndarray] = []
    for _ in range(6):
        collected.extend(kyutai._push_mimi_frames(_tone(440.0, 320), 16000))
    assert len(collected) == 1
    assert collected[0].shape == (1920,)

    dg = RealtimeWebSocketASR(provider="deepgram")
    dg_ev = dg._parse_server_message(
        json.dumps(
            {
                "is_final": True,
                "channel": {"alternatives": [{"transcript": "click Submit", "confidence": 0.98}]},
            }
        )
    )
    assert dg_ev is not None
    assert dg_ev.text == "click Submit"
    assert dg_ev.is_final is True

    oai = RealtimeWebSocketASR(provider="openai-realtime")
    oai_delta = oai._parse_server_message(
        json.dumps(
            {
                "type": "conversation.item.input_audio_transcription.delta",
                "delta": "click",
            }
        )
    )
    assert oai_delta is not None
    assert oai_delta.text == "click"
    assert oai_delta.is_final is False


def test_optional_asr_factory_and_linux_import_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(create_streaming_asr(VoiceConfig(asr_backend="mock")), MockStreamingASR)
    assert isinstance(create_streaming_asr(VoiceConfig(asr_backend="parakeet-mlx")), ParakeetMLXASR)
    assert isinstance(create_streaming_asr(VoiceConfig(asr_backend="kyutai-stt")), KyutaiSTTASR)
    assert isinstance(
        create_streaming_asr(VoiceConfig(asr_backend="moonshine")), MoonshineStreamingASR
    )
    assert isinstance(create_streaming_asr(VoiceConfig(asr_backend="mlx-whisper")), MLXWhisperASR)
    assert isinstance(
        create_streaming_asr(VoiceConfig(asr_backend="deepgram")), RealtimeWebSocketASR
    )

    # Verify "auto" priority: parakeet-mlx -> kyutai-stt -> moonshine -> mlx-whisper.
    installed: set[str] = set()
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name in installed else None,
    )

    installed = {"mlx_whisper"}
    assert isinstance(create_streaming_asr(VoiceConfig(asr_backend="auto")), MLXWhisperASR)
    installed = {"moonshine_voice", "mlx_whisper"}
    assert isinstance(create_streaming_asr(VoiceConfig(asr_backend="auto")), MoonshineStreamingASR)
    installed = {"moshi_mlx", "rustymimi", "moonshine_voice", "mlx_whisper"}
    assert isinstance(create_streaming_asr(VoiceConfig(asr_backend="auto")), KyutaiSTTASR)
    installed = {"parakeet_mlx", "moshi_mlx", "rustymimi"}
    assert isinstance(create_streaming_asr(VoiceConfig(asr_backend="auto")), ParakeetMLXASR)

    # Verify missing optional packages fail cleanly only on .start() with ImportError.
    real_import = builtins.__import__
    blocked = {"parakeet_mlx", "moshi_mlx", "rustymimi", "moonshine_voice", "mlx_whisper", "websockets"}

    def _blocked_import(
        name: str,
        globals_dict: Any = None,
        locals_dict: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        root = name.split(".", 1)[0]
        if root in blocked:
            raise ImportError(f"Simulated missing package: {root}")
        return real_import(name, globals_dict, locals_dict, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    async def _check_start_errors() -> None:
        adapters = [
            ParakeetMLXASR(),
            KyutaiSTTASR(),
            MoonshineStreamingASR(),
            MLXWhisperASR(),
            RealtimeWebSocketASR(provider="deepgram", api_key="test"),
        ]
        for adapter in adapters:
            assert isinstance(adapter, StreamingASR)
            with pytest.raises(ImportError):
                await adapter.start()

    asyncio.run(_check_start_errors())


def test_energy_vad_adaptive_noise_floor_and_multi_utterance_rollover() -> None:
    rng = np.random.default_rng(7)
    vad = EnergyVAD(sample_rate=16000, frame_ms=20, eou_silence_ms=220, min_speech_ms=80)
    low_noise = (0.002 * rng.standard_normal(320)).astype(np.float32)
    for _ in range(15):
        st = vad.process(low_noise)
        assert not st.is_speech
    assert st.noise_floor_rms > 0.0012

    # Speech above adapted floor still triggers cleanly.
    speech = _tone(520.0, 320, amp=0.08)
    for _ in range(4):
        st = vad.process(speech)
    assert st.speech_started is True

    async def _run_multi_utterance() -> None:
        bridge = SimulatedDesktopBridge()
        await bridge.connect()
        await bridge.start_stream()
        frame = await bridge.latest_frame()
        assert frame is not None

        backend = SpyGroundingBackend(bridge)
        engine = SpeculativeGroundingEngine(backend, GroundingConfig(backend="mock"))
        await engine.asubmit_frame(frame.image, frame.frame_hash)
        controller = SpeculativeVoiceController(engine, bridge)

        # Utterance 1: targetable double click
        await controller.on_transcript_event(TranscriptEvent("double click Settings", False))
        d_ready = await controller.on_transcript_event(
            TranscriptEvent("double click Settings", False)
        )
        assert d_ready.kind == "speculative_ready"
        d_commit1 = await controller.on_transcript_event(
            TranscriptEvent("double click Settings", True)
        )
        assert d_commit1.kind == "commit"
        assert isinstance(d_commit1.action, DoubleClickAction)
        assert controller.state.utterance_id == 1

        # Utterance 2: non-targeted scroll rolls utterance_id forward without grounding
        d_scroll = await controller.on_transcript_event(TranscriptEvent("scroll down", True))
        assert controller.state.utterance_id == 2
        assert d_scroll.kind == "commit"
        assert isinstance(d_scroll.action, ScrollAction)
        assert d_scroll.grounding is None
        assert backend.ground_calls == ["Settings"]

        # Utterance 3: targeted scroll pre-grounds "Items"
        await controller.on_transcript_event(TranscriptEvent("scroll down on Items", False))
        d_scroll_ready = await controller.on_transcript_event(
            TranscriptEvent("scroll down on Items", False)
        )
        assert d_scroll_ready.kind == "speculative_ready"
        assert backend.ground_calls == ["Settings", "Items"]

        await bridge.close()

    asyncio.run(_run_multi_utterance())


def test_parakeet_and_mlx_whisper_adapters_with_fake_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeStream:
        def __init__(self) -> None:
            self.chunks: list[np.ndarray] = []
            self.result = SimpleNamespace(text="", finalized_tokens=[], draft_tokens=[])

        def __enter__(self) -> _FakeStream:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def add_audio(self, chunk: np.ndarray) -> None:
            self.chunks.append(np.asarray(chunk))
            if len(self.chunks) == 1:
                self.result = SimpleNamespace(
                    text="click",
                    finalized_tokens=[],
                    draft_tokens=[SimpleNamespace(text="click")],
                )
            else:
                self.result = SimpleNamespace(
                    text="click Submit",
                    finalized_tokens=[SimpleNamespace(text="click")],
                    draft_tokens=[SimpleNamespace(text=" Submit")],
                )

    class _FakeModel:
        preprocessor_config = SimpleNamespace(sample_rate=16000)

        def transcribe_stream(self, context_size: tuple[int, int], depth: int = 1) -> _FakeStream:
            assert context_size == (256, 256)
            assert depth == 1
            return _FakeStream()

    fake_parakeet = SimpleNamespace(from_pretrained=lambda model_id: _FakeModel())
    fake_whisper = SimpleNamespace(
        transcribe=lambda audio, **kwargs: {"text": "click Search"}
    )
    monkeypatch.setitem(sys.modules, "parakeet_mlx", fake_parakeet)
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_whisper)

    async def _run() -> None:
        pk = ParakeetMLXASR()
        await pk.start()
        evs1 = await pk.feed_audio(_tone(440.0, 320), 16000)
        assert len(evs1) == 1
        assert evs1[0].text == "click"
        assert evs1[0].stability_score == pytest.approx(0.0)
        evs2 = await pk.feed_audio(_tone(440.0, 320), 16000)
        assert evs2[0].text == "click Submit"
        assert evs2[0].stable_prefix == "click"
        assert evs2[0].draft_suffix == "Submit"
        assert evs2[0].stability_score == pytest.approx(0.5)
        flushed = await pk.flush()
        assert flushed is not None and flushed.is_final and flushed.text == "click Submit"
        await pk.close()

        wh = MLXWhisperASR(step_ms=60, eou_silence_ms=220)
        await wh.start()
        speech = _tone(440.0, 320, amp=0.15)
        silence = np.zeros(320, dtype=np.float32)
        partials: list[TranscriptEvent] = []
        for _ in range(5):
            partials.extend(await wh.feed_audio(speech, 16000))
        assert any(not ev.is_final and ev.text == "click Search" for ev in partials)
        finals: list[TranscriptEvent] = []
        for _ in range(11):
            finals.extend(await wh.feed_audio(silence, 16000))
        assert len(finals) == 1
        assert finals[0].is_final is True
        assert finals[0].text == "click Search"
        await wh.close()

    asyncio.run(_run())

