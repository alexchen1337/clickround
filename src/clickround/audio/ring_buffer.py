"""Lock-free-style circular float32 audio ring buffer and adaptive energy VAD."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import numpy as np


def _to_mono_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        arr_f = arr.astype(np.float32) / scale
    else:
        arr_f = arr.astype(np.float32, copy=False)
    if arr_f.ndim > 1:
        if arr_f.ndim == 2 and arr_f.shape[1] <= 8 and arr_f.shape[0] > arr_f.shape[1]:
            arr_f = arr_f.mean(axis=1, dtype=np.float32)
        elif arr_f.ndim == 2 and arr_f.shape[0] <= 8:
            arr_f = arr_f.mean(axis=0, dtype=np.float32)
        else:
            arr_f = arr_f.reshape(-1)
    return np.ascontiguousarray(arr_f.reshape(-1), dtype=np.float32)


class AudioRingBuffer:
    """Thread-safe circular ``np.float32`` PCM ring buffer indexed by monotonic cursor."""

    def __init__(self, capacity_samples: int = 16000 * 30) -> None:
        if capacity_samples <= 0:
            raise ValueError(f"capacity_samples must be positive, got {capacity_samples}")
        self._capacity = int(capacity_samples)
        self._buf = np.zeros(self._capacity, dtype=np.float32)
        self._cursor = 0
        self._filled = 0
        self._lock = threading.RLock()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def capacity_samples(self) -> int:
        return self._capacity

    @property
    def cursor(self) -> int:
        with self._lock:
            return self._cursor

    @property
    def oldest_cursor(self) -> int:
        with self._lock:
            return self._cursor - self._filled

    def __len__(self) -> int:
        with self._lock:
            return self._filled

    def push(self, samples: np.ndarray) -> int:
        """Append PCM samples to the ring buffer and return the updated monotonic cursor."""
        arr = _to_mono_float32(samples)
        n = int(arr.size)
        with self._lock:
            if n == 0:
                return self._cursor
            if n >= self._capacity:
                tail = arr[-self._capacity :]
                tail_start = self._cursor + n - self._capacity
                pos = tail_start % self._capacity
                first = self._capacity - pos
                self._buf[pos:] = tail[:first]
                if first < self._capacity:
                    self._buf[: self._capacity - first] = tail[first:]
                self._cursor += n
                self._filled = self._capacity
                return self._cursor

            pos = self._cursor % self._capacity
            first = min(n, self._capacity - pos)
            self._buf[pos : pos + first] = arr[:first]
            rem = n - first
            if rem > 0:
                self._buf[:rem] = arr[first:]
            self._cursor += n
            self._filled = min(self._capacity, self._filled + n)
            return self._cursor

    def read_last(self, num_samples: int) -> np.ndarray:
        """Return up to the most recent ``num_samples`` samples as a contiguous float32 array."""
        if num_samples <= 0:
            return np.empty(0, dtype=np.float32)
        with self._lock:
            count = min(int(num_samples), self._filled)
            if count <= 0:
                return np.empty(0, dtype=np.float32)
            return self.read_slice(self._cursor - count, self._cursor)

    def read_slice(
        self,
        start_cursor: int,
        end_cursor: int | None = None,
    ) -> np.ndarray:
        """Read samples spanning ``[start_cursor, end_cursor)`` clamped to available history."""
        with self._lock:
            end = self._cursor if end_cursor is None else min(int(end_cursor), self._cursor)
            oldest = self._cursor - self._filled
            start = max(int(start_cursor), oldest)
            if end <= start:
                return np.empty(0, dtype=np.float32)
            count = end - start
            start_pos = start % self._capacity
            first = min(count, self._capacity - start_pos)
            if first == count:
                return self._buf[start_pos : start_pos + count].copy()
            return np.concatenate(
                (self._buf[start_pos:], self._buf[: count - first])
            ).astype(np.float32, copy=False)

    def clear(self) -> None:
        """Zero out stored audio samples and reset cursor state."""
        with self._lock:
            self._buf.fill(0.0)
            self._cursor = 0
            self._filled = 0


@dataclass(slots=True)
class VADState:
    """Frame-level energy VAD classification and utterance hangover state."""

    is_speech: bool
    rms_db: float
    noise_floor_rms: float
    speech_started: bool
    end_of_utterance: bool
    speech_duration_ms: float
    silence_duration_ms: float


class EnergyVAD:
    """Adaptive noise-floor RMS and speech-band energy VAD with hangover EOU trigger."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        eou_silence_ms: int = 220,
        min_speech_ms: int = 80,
        threshold_ratio: float = 2.6,
        *,
        min_noise_floor_rms: float = 1e-4,
        initial_noise_floor_rms: float = 1e-3,
        high_band_hz: float = 200.0,
        high_band_ratio_threshold: float = 0.15,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if frame_ms <= 0:
            raise ValueError(f"frame_ms must be positive, got {frame_ms}")
        if eou_silence_ms <= 0:
            raise ValueError(f"eou_silence_ms must be positive, got {eou_silence_ms}")
        if min_speech_ms < 0:
            raise ValueError(f"min_speech_ms must be non-negative, got {min_speech_ms}")
        if threshold_ratio <= 1.0:
            raise ValueError(f"threshold_ratio must be > 1.0, got {threshold_ratio}")

        self.sample_rate = int(sample_rate)
        self.frame_ms = int(frame_ms)
        self.eou_silence_ms = int(eou_silence_ms)
        self.min_speech_ms = int(min_speech_ms)
        self.threshold_ratio = float(threshold_ratio)
        self.min_noise_floor_rms = float(min_noise_floor_rms)
        self.initial_noise_floor_rms = max(
            self.min_noise_floor_rms, float(initial_noise_floor_rms)
        )
        self.high_band_hz = float(high_band_hz)
        self.high_band_ratio_threshold = float(high_band_ratio_threshold)

        self._noise_floor_rms = self.initial_noise_floor_rms
        self._speech_started = False
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0

    def reset(self) -> None:
        """Reset utterance accumulators and adaptive noise floor."""
        self._noise_floor_rms = self.initial_noise_floor_rms
        self._speech_started = False
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0

    def _high_band_metrics(self, frame: np.ndarray) -> tuple[bool, float]:
        n = int(frame.size)
        if n < 16:
            return True, 1.0
        centered = frame.astype(np.float64) - float(np.mean(frame, dtype=np.float64))
        total_energy = float(np.sum(centered * centered))
        if total_energy <= 1e-18:
            return False, 0.0
        freqs = np.fft.rfftfreq(n, d=1.0 / float(self.sample_rate))
        power = np.abs(np.fft.rfft(centered)) ** 2
        if power.size <= 1:
            return True, 1.0
        ac_power = float(np.sum(power[1:]))
        if ac_power <= 1e-18:
            return False, 0.0
        high_mask = freqs >= self.high_band_hz
        high_power = float(np.sum(power[high_mask]))
        ratio = high_power / ac_power
        return ratio >= self.high_band_ratio_threshold, ratio

    def process(self, samples: np.ndarray) -> VADState:
        """Evaluate a PCM frame and advance speech/silence hangover state."""
        arr = _to_mono_float32(samples)
        if arr.size == 0:
            rms_db = float(20.0 * math.log10(max(self._noise_floor_rms, 1e-10)))
            return VADState(
                is_speech=False,
                rms_db=rms_db,
                noise_floor_rms=self._noise_floor_rms,
                speech_started=self._speech_started,
                end_of_utterance=False,
                speech_duration_ms=self._speech_duration_ms,
                silence_duration_ms=self._silence_duration_ms,
            )

        frame_dur_ms = (float(arr.size) / float(self.sample_rate)) * 1000.0
        rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        rms_db = float(20.0 * math.log10(max(rms, 1e-10)))

        high_band_ok, band_ratio = self._high_band_metrics(arr)
        threshold = self._noise_floor_rms * self.threshold_ratio
        is_speech = (rms > threshold) and high_band_ok

        if is_speech:
            self._speech_duration_ms += frame_dur_ms
            self._silence_duration_ms = 0.0
            if self._speech_duration_ms >= float(self.min_speech_ms):
                self._speech_started = True
            return VADState(
                is_speech=True,
                rms_db=rms_db,
                noise_floor_rms=self._noise_floor_rms,
                speech_started=self._speech_started,
                end_of_utterance=False,
                speech_duration_ms=self._speech_duration_ms,
                silence_duration_ms=0.0,
            )

        # Only adapt noise floor with in-band (or quiet) frames so low-frequency hum
        # does not mask quiet voice frequencies.
        noise_sample = rms if high_band_ok else rms * math.sqrt(max(0.0, band_ratio))
        self._noise_floor_rms = max(
            self.min_noise_floor_rms,
            0.90 * self._noise_floor_rms + 0.10 * noise_sample,
        )

        if self._speech_started:
            self._silence_duration_ms += frame_dur_ms
            if self._silence_duration_ms >= float(self.eou_silence_ms):
                state = VADState(
                    is_speech=False,
                    rms_db=rms_db,
                    noise_floor_rms=self._noise_floor_rms,
                    speech_started=True,
                    end_of_utterance=True,
                    speech_duration_ms=self._speech_duration_ms,
                    silence_duration_ms=self._silence_duration_ms,
                )
                self._speech_started = False
                self._speech_duration_ms = 0.0
                self._silence_duration_ms = 0.0
                return state
            return VADState(
                is_speech=False,
                rms_db=rms_db,
                noise_floor_rms=self._noise_floor_rms,
                speech_started=True,
                end_of_utterance=False,
                speech_duration_ms=self._speech_duration_ms,
                silence_duration_ms=self._silence_duration_ms,
            )

        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0
        return VADState(
            is_speech=False,
            rms_db=rms_db,
            noise_floor_rms=self._noise_floor_rms,
            speech_started=False,
            end_of_utterance=False,
            speech_duration_ms=0.0,
            silence_duration_ms=0.0,
        )


__all__ = [
    "AudioRingBuffer",
    "EnergyVAD",
    "VADState",
]
